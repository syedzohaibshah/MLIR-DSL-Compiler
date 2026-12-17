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
- **F3. `VIEW`** — range, sign, alignment, freed and unknown base, arity, the
  flatten of a view of a view, and `@N` operands.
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

## The `VIEW` tests

`VIEW base offset length` makes a handle for a byte range of another buffer.
See `doc/view-instruction-design.md`.

| File | What it checks | Why it matters |
|------|----------------|----------------|
| `ok_view_basic.txt` | `COPY_H2D` and `COPY_D2H` through a view | Decision 1: a view is usable wherever a buffer is |
| `ok_view_partial_window.txt` | A view at a non-zero offset | The KV-cache write shape (design 3.3) |
| `ok_view_of_view_offsets_add.txt` | The flatten, parent at offset 48 | A size check run against the PARENT would reject this legal program |
| `ok_view_indirect_arguments.txt` | All three operands as `@N`, offset built with `ADD` | The loop form the generator will emit |
| `err_view_range_past_end.txt` | `24 + 16 > 32` (E3) | A view must not name bytes outside its base |
| `err_view_negative_offset.txt` | Offset `-4` (E1) | `-4 % 4 == 0`, so alignment alone would pass it |
| `err_view_zero_length.txt` | Length 0 (E2) | Same rule as `ALLOC` (R1) |
| `err_view_unaligned_offset.txt` | Offset 2 (E4) | A view must not start mid-float |
| `err_view_unaligned_length.txt` | Length 6 (E5) | Same reason |
| `err_view_freed_base.txt` | Base freed first (E6) | A view of dead memory |
| `err_view_unallocated_base.txt` | Base never allocated (E6) | |
| `err_view_negative_base.txt` | Base `-1` | The VM must not index its own vector out of range |
| `err_view_two_args.txt` | `VIEW 0 8` | Arity |

**Why `ok_view_of_view_offsets_add.txt` uses offset 48.** A parent view at
offset 0 cannot catch a flatten bug: the flattened offset equals the original,
so a check against the wrong size still gives the right answer. The parent must
sit at a non-zero offset for the test to mean anything.

### F4. `VIEW` lifetime: `FREE` and the leak sweep (step 3c)

A view is a handle into another buffer's memory. Freeing the base while a view
still points into it would return those bytes to the allocator with a live
handle aimed at them. These files cover the rules that stop that.

| File | What it checks | Why it matters |
|------|----------------|----------------|
| `err_view_free_base_with_live_view.txt` | E7: a base with `view_count > 0` cannot be freed | The core safety rule |
| `err_view_free_base_twice_with_view.txt` | E7 reads the slot it is given | A shared counter would free the wrong buffer |
| `ok_view_free_base_after_its_only_view.txt` | `view_count` goes back to 0 and the base frees | E7 must be a counter, not a one-way flag |
| `ok_view_free_order_views_first.txt` | E8: two views, then the base, runs clean | The order E7 forces must work |
| `err_view_leak_not_freed.txt` | E15: a live view at `EOF` is reported | The sweep must see views |
| `err_view_leak_base_and_view.txt` | E15: a leaked view is reported before its base | **The two-pass proof.** See below |

**Why `err_view_leak_base_and_view.txt` is the important one.** The end-of-run
sweep makes two passes: views first, then buffers. A single pass in handle
order would reach the base first, hit E7 (it has a live view), stop, and leak
the view it was sent to clean up. Only this file separates the two designs --
every other file here passes under either one.

**Why `err_view_leak_not_freed.txt` leaves the base alive.** It frees a
different buffer (handle 0, which has no views) and leaves the view's base
alone. Freeing that base would trip E7, and the file would test E7 instead of
the leak. Without the extra `ALLOC` the file would be identical to
`err_view_free_base_with_live_view.txt` and would prove nothing new.

### F5. `VIEW_MOVE` (step 4)

A move slides a window along its base. The base and the length never change.
The offset is measured from the **start of the base**, not from where the view
sits now and never from the arena.

| File | What it checks | Why it matters |
|------|----------------|----------------|
| `ok_view_move_basic.txt` | Three moves on one view | The normal path |
| `ok_view_move_to_last_row.txt` | Offset 48, length 16, base 64 | The boundary. An off-by-one rejects it |
| `ok_view_move_indirect_offset.txt` | `SET`, `ADD`, `VIEW_MOVE @0` | The KV-cache pattern `ADD` exists for |
| `ok_view_move_writes_through_the_window.txt` | Copy lands at row 2, not row 0 | A moved view still reads and writes |
| `err_view_move_past_end.txt` | Offset 64 on a 64-byte base (E10) | The range check must use the **base's** size |
| `err_view_move_on_buffer.txt` | Moving handle 0 (E11) | A buffer owns its memory |
| `err_view_move_on_freed_view.txt` | Moving a freed view (E11) | |
| `err_view_move_unknown_handle.txt` | Handle 99 | Without the VM check this indexes out of range |
| `err_view_move_unaligned_offset.txt` | Offset 2 (E4) | A window must not split a float |
| `err_view_move_negative_offset.txt` | Offset -4 | `-4 % 4 == 0`, so alignment alone lets it pass |
| `err_view_move_one_arg.txt` | `VIEW_MOVE 1` | Arity, caught by the verifier |
| `err_view_move_free_base_after_move.txt` | `FREE` the base after a move (E7) | A move must not disturb `view_count` |

**What no bytecode file here can prove.** That a move is **absolute**, not a
step. Two `VIEW_MOVE 1 16` lines in a row must leave the view at 16, not 32 —
but only a data check shows the difference, and these files mostly check that
the run succeeds. The unit test
`vm VIEW_MOVE: the offset is absolute in the base, not a step` covers it.

**What these files still do NOT cover.** `live_buffer_count` and
`live_view_count` are private and no instruction reads them. A count that
drifts is invisible here, and a green run proves nothing about it. The
`leak_sweep_*` tests in `src/unit_tests.cpp` cover that layer.

## A design note (learned earlier)

Parse and execute are two phases. `loadFromFile` parses the WHOLE file into
opcodes first; `execute` runs them after. So `EOF` mid-file only stops EXECUTION
of later lines -- every line is still PARSED. A syntax error after `EOF` still
fails at parse time. `err_end_eof_in_middle.txt` therefore uses valid syntax after
`EOF` (a double free that would fail only if executed). The verifier rejects it
before execution because `EOF` must be the last instruction (rule R10).
