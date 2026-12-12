# Gap tests

Each file here describes the behaviour the runtime **should** have for one open issue. Most of them **fail today**. A `FAIL` here is a known open issue, not a broken test. When the issue is fixed, its test changes to `PASS`.

The naming rule is the same as in `../tests/`: `err_*` must return an Error, `ok_*` must return ok.

## How to run

From `runtime/bytecode-vm/`:

```
cmake --build build
src/test-bytecode/gaps/run_all.sh
```

One file:

```
./build/test_runner src/test-bytecode/gaps/ok_free_indirect.txt
```

## The cases

Indices in the explanations are 0-based instruction indices, the same as `BR` and `COND_BR` use.

### A. `@N` does not work for every operand

`dispatch()` reads a register for some operands only. These files use `@N` where it is ignored today.

| File | Operand | Today | After the fix |
|---|---|---|---|
| `ok_free_indirect.txt` | `FREE @0` | frees buffer 0 (the register number), then `FREE 0` is a double free | frees buffer 1, then buffer 0 |
| `ok_copy_h2d_size_indirect.txt` | `COPY_H2D` size | size becomes 5 (the register number), size mismatch | size is 16 |
| `ok_copy_d2h_size_indirect.txt` | `COPY_D2H` size | size becomes 100, emunpu returns out of range | size is 16 |
| `ok_br_indirect_target.txt` | `BR` target | target becomes 50, out of bounds | jumps to index 3 (`EOF`) |
| `ok_condbr_indirect_target.txt` | `COND_BR` target | target becomes 50, out of bounds | jumps to index 4 (`EOF`) |
| `ok_set_value_from_register.txt` | `SET` value | writes 0, then `ALLOC @1` has size 0 | copies 16 from register 0 |

`ok_set_value_from_register.txt` depends on a design decision: does `SET 1 @0` mean "copy register 0 into register 1"? If the team decides `@` is not allowed in `SET`, change this file to an `err_` test.

### B. Buffer lifecycle

| File | Issue | Today | After the fix |
|---|---|---|---|
| `ok_cleanup_loop_frees_all.txt` | the cleanup loop of `bytecode12*.txt`, in small form | `FREE @4` frees buffer 4, which does not exist | frees buffers 2, 1, 0 |
| `err_leak_buffer_not_freed.txt` | a buffer is never freed | runs ok, the leak is silent | **depends on the ownership policy** (see `runtime/context.md`). If a leak is an error, this passes. If a leak is a warning, rename it to `ok_`. |

### C. Host I/O

| File | Issue | Today | After the fix |
|---|---|---|---|
| `err_copy_d2h_huge_output_slot.txt` | output slot id 2000000000 | `prepareOutputSlot` resizes to ~2e9 entries and the process crashes (`std::bad_alloc`), so no verdict line prints | clean Error: output slot out of range |

### D. LAUNCH dimensions are not checked against buffer sizes

Every buffer below is 16 bytes (4 floats) unless stated. emunpu does not compare the dimensions with the tensor size, so the kernel reads and writes past the end of the tensor, into other tensors in the same global memory. The run returns ok. That is silent memory corruption.

| File | Launch | Needs | Has |
|---|---|---|---|
| `err_launch_matmul_dims_exceed_buffers.txt` | MATMUL M=N=K=16 | 1024 bytes per operand | 16 |
| `err_launch_relu_count_exceeds_buffer.txt` | ACTIVATION count=1000, kind=0 (RELU) | 4000 bytes | 16 |
| `err_launch_vec_add_count_exceeds_buffer.txt` | VEC_ADD count=1000 | 4000 bytes | 16 |
| `err_launch_bias_period_exceeds_bias.txt` | BIAS_ADD out_features=100 | bias of 400 bytes | 8 |
| `ok_launch_matmul_nonsquare.txt` | MATMUL 2x4 by 4x3 | 32, 48, 24 bytes | exactly that |

`ok_launch_matmul_nonsquare.txt` is a **guard**. It should pass today, and it must still pass after the dimension checks are added. It stops a check that is too strict.

### E. COPY size and buffer checks (D14 step 2b)

`test_runner` gives input slots 0..7 a size of 16 bytes each. The `COPY_H2D` tests rely on this.

| File | Issue | Today | After the fix |
|---|---|---|---|
| `err_copy_h2d_zero_size.txt` | size 0 | rejected by the slot check, with a message about 16 bytes | VM rejects size 0 first |
| `err_copy_h2d_negative_size.txt` | size -16 | rejected by the slot check, with a message about 16 bytes | VM rejects size first |
| `err_copy_h2d_negative_size_indirect.txt` | size `@5` = -16 | same as above | same, after resolving `@5` |
| `err_copy_d2h_zero_size.txt` | size 0 | "output slot is out of bounds" (misleading) | VM rejects size first, with a size message |
| `err_copy_d2h_negative_size.txt` | size -16 | same misleading message | same as above |
| `err_copy_d2h_negative_size_indirect.txt` | size `@5` = -16 | same misleading message | same, after resolving `@5` |
| `err_copy_h2d_oversize_buffer.txt` | 16 bytes into an 8-byte buffer | emunpu decides (may overrun on CUDA) | VM rejects: copy larger than buffer |
| `err_copy_d2h_oversize_buffer.txt` | 16 bytes out of an 8-byte buffer | emunpu decides | VM rejects: copy larger than buffer |
| `ok_copy_partial_buffer.txt` | 16 bytes into a 64-byte buffer | passes | **guard**: must still pass. A copy smaller than the buffer is legal. |

The `err_` files pass today when the copy is rejected for any reason. After the fix, read `detail.log` and check the **message**. It must name the size or the buffer. A message from the device means the VM check did not run.

## Tests that are not here

Some issues cannot be reached from a bytecode file, because `test_runner` does not call `getOutput` or the signature checks in `setInput`. Those are in `src/unit_tests.cpp`. Run them with `./build/unit_tests`.

## G. `VIEW` lifetime rules -- moved out

Section G held three files for the `FREE` rules around views (E7, E8, E15).
Step 3c is done, so those files now live in `../tests/`. They are no longer
gaps.

One thing they still cannot do: read `live_buffer_count` and `live_view_count`.
No instruction exposes them, so a count that drifts stays invisible to every
file here. The `leak_sweep_*` tests in `src/unit_tests.cpp` cover that.
