# Runtime test cases

Small bytecode files. Each one targets one or two things. Together they test the
whole runtime: the parser, the VM control flow, the registers, the device
boundary, and real kernel compute. The goal is not only to confirm the error
handling we added. The goal is to run the whole VM and find where it lacks.

## How to run

Build the runner once, from `runtime/bytecode-vm`:

```
clang++ -std=c++14 -I src -I src/hal -I ../../emunpu-sim/include \
  src/bytecode.cpp src/io_handle.cpp src/vm_core.cpp \
  src/hal/emunpu_device.cpp src/test_runner.cpp \
  -L ../../emunpu-sim/build -lemunpu -lm -o test_runner
```

Run all tests from this folder:

```
./run_all.sh
```

The summary prints one line per test: `PASS` / `FAIL`, the name, and a short
detail. The noisy device logs go to `detail.log`, so the table stays readable.

Run one test directly:

```
../../../test_runner err_parse_bad_number.txt
```

## The naming rule

The runner decides the expected result from the file name:

- `err_*` -> the VM MUST return an Error. PASS means it failed as intended.
- `ok_*`  -> the VM MUST return ok. PASS means it ran clean.

So `PASS` always means "behaved as the name promised", for both kinds.

## Groups

- **A. Parser** — bad number, empty register, trailing junk, double `@`, float,
  comments and blanks.
- **B. Opcodes** — unknown name, case sensitivity, wrong argument count.
- **C. Program end** — no `EOF`, `EOF` mid-file, `EOF` with an argument, empty file.
- **D. Alloc / free** — negative/zero/odd size, double free, free unallocated,
  use-after-free, many allocs.
- **E. Copy** — size mismatch, bad input slot, bad buffer, valid round trip.
- **F. Registers** — read before set, negative id, set/inc/dec, `@reg` indirection.
- **F2. `ADD`** — overflow and underflow (literal and `@N`), unset register,
  wrong arity, `@N` as the first argument, plus three real uses: a computed
  copy size, a negative addend, and a byte offset stepped in a loop.
- **G. Control flow** — `BR` out of range, `COND_BR` target/register, forward
  skip, a real countdown loop, and an infinite loop (must hit the step limit).
- **H. LAUNCH / kernels** — unknown op, wrong shape, bad buffer, truncated
  header, negative count, plus real RELU / VEC_ADD / MATMUL runs.
- **I. End to end** — a small matmul -> relu -> download program.

## Probe tests (expected result UNCERTAIN -- read these first)

These were written to find gaps, not to confirm known behaviour. If one does not
behave as guessed, that is a finding, not a broken test. Check each against the
code and decide what the VM SHOULD do.

| File | Question it probes | Guess |
|------|--------------------|-------|
| `err_parse_float_value.txt` | Does `strtol` reject `1.5`? (It reads `1`, leaves `.5` -> trailing junk) | FAIL |
| `err_parse_double_at.txt` | `@@3` -- does the empty-register / strtol guard catch it? | FAIL |
| `err_op_lowercase.txt` | Are opcode names case sensitive? `alloc` should be unknown | FAIL |
| `err_op_alloc_two_args.txt` | `ALLOC 16 32` -- arity is checked by `args.size()==1` | FAIL |
| `err_op_set_too_many.txt` | `SET 0 1 2` -- too many args | FAIL |
| `err_end_no_eof.txt` | No `EOF` line. Rule R10: the verifier rejects it at load time. | FAIL |
| `err_end_eof_in_middle.txt` | `EOF` is not the last line. Rule R10 rejects it before execution. | FAIL |
| `ok_end_empty_file.txt` | Empty file -- load ok, execute nothing? | ok |
| `err_end_eof_with_arg.txt` | `EOF 1` -- dispatch wants `args.size()==0` | FAIL |
| `err_alloc_zero.txt` | Is `ALLOC 0` rejected? VM checks `size < 0` only, not `<= 0` | UNCERTAIN |
| `err_use_after_free.txt` | Copy into a freed buffer -- is it caught? | FAIL |
| `err_condbr_bad_target.txt` | Is the `COND_BR` jump target range-checked in dispatch? | FAIL |
| `ok_reg_indirect_alloc.txt` | Does `@reg` resolve as the ALLOC size argument? | UNCERTAIN |
| `err_loop_infinite.txt` | `BR 0` forever -- does the step limit stop it? | FAIL (slow) |

Note on `err_loop_infinite.txt`: the step limit is 1e8, so this test runs for a
while before it stops. Expect a short wait.

## The `ADD` tests

`ADD reg value` was added for the `VIEW` work: the VM had `SET`, `INC` and
`DEC`, so it could not step a byte offset by a row size. See
`doc/view-instruction-design.md` section 3.5.

| File | What it checks | Why it matters |
|------|----------------|----------------|
| `ok_add_computes_a_size.txt` | The result is used as a `COPY_H2D` size | Proves `ADD` computes, not only that it returns ok |
| `ok_add_register_and_negative.txt` | Addend is `@N`, and it is negative | `ADD` must also subtract |
| `ok_add_walks_an_offset_loop.txt` | 4 iterations stepping 16 bytes | The exact pattern `VIEW_MOVE` will use |
| `err_add_overflow.txt` | `INT_MAX + 1` | A wrapped offset would address outside its buffer |
| `err_add_underflow.txt` | `INT_MIN + (-1)` | The direction `INC` can never reach |
| `err_add_overflow_indirect.txt` | Two big values, addend in `@N` | The verifier cannot see this; the VM must |
| `err_add_unset_register.txt` | `ADD` before any `SET` | Same rule as `COND_BR` |
| `err_add_register_as_first_arg.txt` | `ADD @0 1` | Rule R8: `REG_ID` is literal-only |
| `err_add_one_arg.txt` | `ADD 0` | Arity |
| `err_add_bad_register_id.txt` | `ADD 999 1` | `REG_ID` range |

**Why the overflow tests matter more than they look.** A register holds a byte
offset. If `ADD` wrapped silently, the offset would become a large negative
number, and the `VIEW` built on it would point outside its base. The range
check in `createView` would catch that one — but only because it tests the
sign first. Do not rely on a second layer to catch a first-layer bug.

## A design note (learned earlier)

Parse and execute are two phases. `loadFromFile` parses the WHOLE file into
opcodes first; `execute` runs them after. So `EOF` mid-file only stops EXECUTION
of later lines -- every line is still PARSED. A syntax error after `EOF` still
fails at parse time. `err_end_eof_in_middle.txt` therefore uses valid syntax after
`EOF` (a double free that would fail only if executed). The verifier rejects it
before execution because `EOF` must be the last instruction (rule R10).
