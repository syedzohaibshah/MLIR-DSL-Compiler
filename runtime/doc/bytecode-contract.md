# Bytecode contract: compiler → runtime

**Version:** 0.4 (draft for agreement)
**Date:** 2026-12-02
**Owner (runtime):** Syed Zohaib Shah
**For:** the compiler team (MLIR lowering and bytecode emission)

This document specifies the bytecode that the compiler must emit, so that the runtime can run it on emunpu-sim. It also states what the runtime guarantees in return. When both teams agree, this document becomes version 1.0. After that, a change to it needs agreement from both teams.

Each item has a status:

- **Implemented**: the runtime accepts it today.
- **Planned**: agreed design; the runtime does not accept it yet.
- **Open**: needs a decision from both teams. See [Open items](#9-open-items).

Runtime details are in [`bytecode-vm-project.md`](bytecode-vm-project.md) and [`../bytecode-vm/validation-design.md`](../bytecode-vm/validation-design.md).

## Contents

1. [File format](#1-file-format)
2. [Header: inputs and outputs](#2-header-version-inputs-and-outputs)
3. [Operands](#3-operands)
4. [Instructions](#4-instructions)
5. [LAUNCH on emunpu](#5-launch-on-emunpu)
   - [5.0 Which operators are proven](#50-which-operators-are-proven)
   - [5.1 Buffer order](#51-buffer-order-two-patterns-not-one)
   - [5.2 Scalar kinds](#52-scalar-kinds)
6. [Rules the compiler must follow](#6-rules-the-compiler-must-follow)
7. [Limits](#7-limits)
8. [What the runtime guarantees](#8-what-the-runtime-guarantees)
9. [Open items](#9-open-items)
10. [Example](#10-example)

## 1. File format

**Status: implemented.**

- Plain text. One instruction on each line: an opcode name, then operands separated by spaces or tabs.
- An empty line is ignored.
- `//` starts a comment. The comment continues to the end of the line. It can be on its own line or after an instruction.
- Every operand is a decimal integer that fits in 32 bits (signed).
- Instructions are numbered from **0**, in file order. Header lines, empty lines, and comment lines do not get a number. A jump target is this 0-based number.
- The last instruction must be `EOF`.

## 2. Header: version, inputs and outputs

**Status: implemented** in the runtime (2026-11-11). The compiler team must confirm it.

The file starts with a version line. Then come one line for each input slot and one line for each output slot. Header lines come before the first instruction.

```
.version 1
.input  <slot> <bytes> <name>
.output <slot> <bytes> <name>
```

| Field | Meaning |
|---|---|
| `.version 1` | The format version. It is the first line. The runtime rejects any other version. |
| `slot` | Slot number. The host uses the same number to give an input or read an output. |
| `bytes` | The exact size of the data in that slot, in bytes. |
| `name` | The name of the tensor in that slot, for example `layers.0.wq`. The host uses it to find the weight. The runtime does not use it for checks. |

A name has only letters, digits, `_`, `.` and `-`. It has no spaces.

**Why the version line.** The version tells the runtime which format the file uses. A later format may add fields, such as dtype and shape. An old runtime that reads a new file would misread those fields. The runtime checks the version first, so it stops with a clear error before it reads anything else.

**Why the name.** The slot and the size tell the runtime what to check. The name tells the host what to load. Without it, the host must hard-code which weight goes in which slot. Then any change in slot numbering on the compiler side breaks the host without any error. The name removes that coupling. The runtime does not check names. It stores them and uses them in messages.

Rules:

- Every program has a header. A file without `.version 1` is an error.
- Each slot number appears at most once for `.input` and at most once for `.output`. Slot numbers do not need to be in order, and they do not need to be contiguous.
- Each declared input must be read by at least one `COPY_H2D`. Each declared output must be written by at least one `COPY_D2H`. An unused declaration is an error.
- Each `COPY_H2D` must read a declared input slot. Each `COPY_D2H` must write a declared output slot.
- The host must set every declared input before the run starts. A missing input is an error at run start.
- The runtime rejects a host input whose size is not equal to the declared size.

A later version adds dtype and shape: `.input <slot> <dtype> <shape> <name>`, for example `.input 0 f32 4x4 x`. See [Open items](#9-open-items).

### Why the header exists

The header declares every slot before the first instruction runs. The runtime checks the host and the program at load time. It finds a missing input, an unused slot, or a wrong size before any device work starts. Without the header, these errors appear only during the run.

## 3. Operands

**Status: implemented.**

An operand is written in one of two forms:

| Form | Example | Meaning |
|---|---|---|
| Number | `16` | The value 16. |
| Register | `@3` | The value that is in register 3 when the instruction runs. |

Each operand has a kind:

| Kind | Meaning | Forms allowed |
|---|---|---|
| **value** | The data that the instruction uses: a size, a buffer id, a slot, a number to store. | number or `@N` |
| **id** | A register id, or a jump target (an instruction number). | number only |

`@N` on an id operand is an error.

## 4. Instructions

**Status: implemented.**

| Instruction | Operands (kind) | Effect |
|---|---|---|
| `ALLOC size` | value | Allocates a device buffer of `size` bytes. Buffer ids are given in order: the first `ALLOC` gives 0, the next gives 1, and so on. |
| `FREE buf` | value | Releases buffer `buf`. |
| `COPY_H2D buf slot size` | value, value, value | Copies `size` bytes from input slot `slot` into buffer `buf`. |
| `COPY_D2H slot buf size` | value, value, value | Copies `size` bytes from buffer `buf` into output slot `slot`. The slot comes first. |
| `LAUNCH op_id n_buf buf… n_scalar scalar…` | all value | Runs a kernel. See [LAUNCH on emunpu](#5-launch-on-emunpu). |
| `SET reg value` | id, value | Writes `value` into register `reg`. |
| `INC reg` | id | Adds 1 to register `reg`. |
| `DEC reg` | id | Subtracts 1 from register `reg`. |
| `VIEW base offset length` | value, value, value | Makes a handle naming bytes `offset` to `offset + length - 1` of buffer `base`. The new handle gets the next id, exactly like `ALLOC`. All three operands may be `@N`. |
| `ADD reg value` | id, value | Adds `value` to register `reg`. `value` may be negative, and may be `@N`. Overflow and underflow are errors (R14). |
| `BR target` | id | Jumps to instruction `target`. |
| `COND_BR reg if_zero if_nonzero` | id, id, id | If register `reg` holds 0, jumps to `if_zero`. If not, jumps to `if_nonzero`. |
| `EOF` | — | Ends the program with success. |

A register must be written with `SET` before it is read.

`ADD` exists because `INC` and `DEC` step by 1 only. A byte offset has to move by a row size, so the `VIEW` work needs it. See `view-instruction-design.md` section 3.5. There is no `MUL`: no case needs one yet.

### 4.1 Views

A view is a handle into another buffer's bytes. It owns no memory.

| | Buffer | View |
|---|---|---|
| Made by | `ALLOC size` | `VIEW base offset length` |
| Owns memory | yes | no |
| Read and write | yes | **yes**, both |
| Valid in `COPY_H2D`, `COPY_D2H`, `LAUNCH` | yes | yes |
| `FREE` does | releases the memory | drops the handle only |

**No instruction asks whether a handle is a view.** A view is used exactly like a buffer. This is the point of the design.

A view of a view is legal. The offsets add, and the new view records the real buffer as its base.

Rules R15 to R18 below apply to views. See `view-instruction-design.md` for the full design.

## 5. LAUNCH on emunpu

**Status: implemented.**

Format:

```
LAUNCH <op_id> <n_buf> <buf_0> … <buf_n-1> <n_scalar> <scalar_0> … <scalar_m-1>
```

All buffers hold fp32 data. Buffers are flat (rank 1); a matrix is stored row-major.

| op_id | Name | Buffers | Scalars | Computes |
|---|---|---|---|---|
| 0 | MATMUL | `A, B, C` | `M, N, K` | `C[M×N] = A[M×K] · B[K×N]`. `transpose_b` exists in `emunpu_matmul`'s own call but this op always passes `0` — GEMM_OP (op id 12) is where real `transpose_b` is exposed. |
| 1 | VEC_ADD | `A, B, C` | `count` | `C[i] = A[i] + B[i]` for `count` elements |
| 2 | RELU | `A, C` | `count` | `C[i] = max(0, A[i])` for `count` elements. Forwards to the same `emunpu_activation` call ACTIVATION (op id 7) uses, with `kind` fixed to RELU — not a separate implementation. |
| 3 | BIAS_ADD | `A, bias, C` | `count, out_features` | `C[i] = A[i] + bias[i mod out_features]` for `count` elements |
| 4 | RMS_NORM | `A, C` **or** `A, gamma, C` | `rows, width, eps_bits` | `C[r][i] = A[r][i] / sqrt(mean(A[r]^2) + eps) * gamma[i]` for each of `rows` rows of `width` elements. `eps_bits` is a `FLOAT_BITS` scalar (was hardcoded to `1e-5` until this was wired). |
| 5 | SOFTMAX | `A, C` | `rows, width, log_softmax` | Row-wise softmax over `rows` rows of `width` elements. `log_softmax = 0` gives `softmax(A)`; `log_softmax = 1` gives `log(softmax(A))`. |
| 6 | TRANSPOSE | `A, C` | `rows, cols` | `C[cols×rows] = transpose(A[rows×cols])`. `rows` and `cols` describe the **input**. Both buffers hold `rows·cols` elements; only the shape differs. |
| 7 | ACTIVATION | `A, C` | `count, kind, alpha_bits, beta_bits` | `C[i] = act(A[i], alpha, beta)` for `count` elements. `kind` selects one of emunpu's 24 activation kinds (0 = RELU, 8 = SiLU, …; see `emunpu/arch.h`'s `emunpu_act_kind_t`). `alpha_bits`/`beta_bits` are `FLOAT_BITS` scalars — always present, even for kinds that ignore them (pass the bits of `0.0f`). Only `LEAKY_RELU`/`ELU` (alpha only) and `CLAMP` (both) read them. See the `FLOAT_BITS` row below. |
| 8 | VECTOR_OP | `A, C` **or** `A, B, C` | `count, kind, bcast_period` | `C[i] = ew(A[i], B[i])` for `count` elements. `kind` selects one of emunpu's 9 element-wise kinds (0 = ADD … 8 = POW; `emunpu/arch.h`'s `emunpu_ew_kind_t`). `n_buf = 2` (`A, C`) is for the 2 unary kinds (`RELU`, `COPY`); `n_buf = 3` (`A, B, C`) is for the other 7 (binary). `dispatch()` cross-checks `n_buf` against `kind` via `emunpu_ew_is_binary(kind)` — a mismatch (binary kind with 2 buffers, or unary with 3) is rejected. `bcast_period = 0` means B has the same shape as A (no broadcast); this is the common case, which is why `bcast_period` is a `PARAM` scalar, not `DIM`. |
| 9 | REDUCE_OP | `A, C` | `rows, width, kind` | `C[r] = reduce(A[r])`, one value per row of `width` elements. `kind` selects one of emunpu's 7 reduce kinds (0 = SUM, 1 = MAX, 2 = MIN, 3 = MEAN, 4 = PROD, 5 = ARGMAX, 6 = ARGMIN). ARGMAX/ARGMIN store an integer row-index through the same fp32-typed `C` buffer every other kind uses — exact for realistic row widths (float holds integers exactly up to 2^24), but shares the GATHER dtype gap (B3). |
| 10 | MATVEC_OP | `A, X, Y` | `M, K` | `Y[M] = A[M×K] · X[K]` — matrix × vector multiply |
| 11 | FMA_OP | `A, B, C` | `count` | `C[i] = A[i]*B[i] + C[i]` for `count` elements — purely elementwise, flat, no row/width structure, not matrix-aware. `C` is read **and** written: the first in-place kernel. Nothing tracks whether `C` was uploaded to before the `LAUNCH`, so an uninitialized `C` is silently accumulated onto rather than rejected. |
| 12 | GEMM_OP | `A, B, C` **or** `A, B, bias, C` | `M, K, N, transpose_b, fuse_relu` | `C = relu?(A*B + bias)`; `bias` broadcasts per output column (`n_buf = 3` skips it, `n_buf = 4` applies it). Real `transpose_b` support. Internally fuses three device calls: `emunpu_matmul`, then (if bias) an `EW_ADD` with `bcast_period = N`, then (if `fuse_relu`) an `EW_RELU`. |
| 13 | LAYER_NORM | `A, C` **or** `A, C, gamma` **or** `A, C, gamma, beta` | `rows, width, eps_bits` | `C[r][i] = (A[r][i] - mean(A[r])) / sqrt(var(A[r]) + eps) * gamma[i] + beta[i]`. `n_buf = 3` applies gamma only (beta stays `0`); `n_buf = 4` applies both. |
| 14 | LINEAR_OP | `A, B, C` **or** `A, B, bias, C` | `M, K, N, transpose_b, has_activation, kind, alpha_bits, beta_bits` | `C = act?(A*B + bias)` — GEMM generalized from ReLU-only to any of the 24 ACTIVATION kinds. `has_activation = 0` passes `nullptr` for emunpu's `act` epilogue struct; `= 1` builds `{kind, alpha, beta}` from the trailing 3 scalars. Scalar order is `M, K, N`, matching GEMM/MATMUL. |
| 15 | GATHER_OP | `table, indices, C` | `table_rows, count, width` | `C[i,:] = table[indices[i],:]` for `count` rows of `width` elements — embedding lookup. **The `indices` buffer is fp32**, like every other buffer, because `ALLOC` has no dtype operand yet (open item D2). Write each index as a float **value** (`2.0`), not as a bit pattern — emunpu loads indices numerically. An index outside `0 .. table_rows-1` is rejected with a clear error. A non-integral index (`2.7`) is **silently truncated** toward zero; the compiler must emit whole-number index values. This constraint disappears when D2 lands. |

RMS_NORM's `gamma` (the learned per-column scale) is optional. `n_buf = 2` (`A, C`) skips it; `n_buf = 3` (`A, gamma, C`) applies it. The runtime picks the meaning of each buffer slot from `n_buf`, the same way ACTIVATION (`n_buf = 2`) and VEC_ADD (`n_buf = 3`) already differ. No new LAUNCH encoding was needed for this.

LAYER_NORM's `gamma`/`beta` use the same `n_buf`-driven pattern, but with one more step: `n_buf = 3` means gamma **only** (not an arbitrary "3rd optional buffer") — buffer slot 2 is always gamma when present, and beta only exists at `n_buf = 4` (buffer slot 3). There is no `n_buf = 3` form for "beta only, no gamma."

**O9 decided (2026-11-21): one shared op id per emunpu call family, with the kind as an `ENUM` scalar.** ACTIVATION (op id 7) was the first instance — it covers RELU, SiLU, GELU, sigmoid, tanh and 15 more kinds behind one op id, instead of one op id per kind. op id 2 (RELU) keeps its own LAUNCH shape (`count` only, no `kind` scalar) for compatibility, but no longer has its own implementation — `dispatch()` forwards it into the same code path as ACTIVATION, with `kind` fixed rather than read from `args`. VECTOR_OP (op id 8, 9 element-wise kinds) and REDUCE_OP (op id 9, 7 reduce kinds) followed the same pattern.

**GATHER_OP (op id 15) is implemented and proven** — it runs in the Llama forward pass (`runtime/down-sized-llama3-explained/llama_step5.txt`). The earlier note that gather was blocked is out of date.

**RoPE is still not available, and it is not one missing kernel row.** emunpu has no rotation kernel, and RoPE cannot be assembled from the element-wise kinds we have: every one of them is positionwise (output `i` reads input `i`), while RoPE's `x'[2i]` reads `x[2i+1]`. That is an element-level permutation, and no instruction in this set can move data between positions within a row. Adding RoPE means a new op id and a new `do_*` body, not a new combination. See `runtime/down-sized-llama3-explained/llama-bytecode-explain.md` §6.

### 5.0 Which operators are proven

Every op id in the table below has a signature row and a `do_*` body. They are
not equally tested. "Proven end to end" means it runs inside the generated
Llama forward pass and its result was checked against a NumPy reference.

| op_id | Name | Implemented | Proven end to end |
|---|---|---|---|
| 1 | VEC_ADD | yes | **yes** — residuals, head joining, mask add |
| 4 | RMS_NORM | yes | **yes** — with gamma, 3 rows |
| 5 | SOFTMAX | yes | **yes** — 3 rows of width 3, masked |
| 7 | ACTIVATION | yes | **yes** — SiLU, kind 8 |
| 8 | VECTOR_OP | yes | **yes** — EW_MUL, both `bcast_period` 0 and 1 |
| 12 | GEMM_OP | yes | **yes** — `transpose_b = 1`, for Q·Kᵀ |
| 14 | LINEAR_OP | yes | **yes** — every projection |
| 15 | GATHER_OP | yes | **yes** — embedding lookup, fp32 indices |
| 0 | MATMUL | yes | no — superseded by GEMM_OP/LINEAR_OP |
| 2 | RELU | yes | no — unit tests only |
| 3 | BIAS_ADD | yes | no — unit tests only |
| 6 | TRANSPOSE | yes | no — not needed; `transpose_b` covers Q·Kᵀ |
| 9 | REDUCE_OP | yes | no — unit tests only |
| 10 | MATVEC_OP | yes | no — unit tests only |
| 11 | FMA_OP | yes | no — unit tests only |
| 13 | LAYER_NORM | yes | no — Llama uses RMS_NORM |

The proven set is the one a Llama-3 lowering needs. The rest are available but
have only been exercised by hand-written tests, so a compiler relying on them
should expect to be the first real user.

**The reference program** is
`runtime/down-sized-llama3-explained/llama_step5.txt`: 59 `LAUNCH` lines, 91
buffers, 32 input slots, a complete forward pass at sequence length 3. A
compiler team can diff its own output against that file.

### 5.1 Buffer order: two patterns, not one

Optional buffers are selected by `n_buf`, but **the position of the optional
buffer is not the same in every kernel.** Both forms are live today:

| Kernel | `n_buf` | Buffer order | Optional buffer sits at |
|---|---|---|---|
| RMS_NORM (4) | 2 | `A, C` | — |
| RMS_NORM (4) | 3 | `A, gamma, C` | index **1**, before the output |
| LAYER_NORM (13) | 2 | `A, C` | — |
| LAYER_NORM (13) | 3 | `A, C, gamma` | index **2**, after the output |
| LAYER_NORM (13) | 4 | `A, C, gamma, beta` | indices 2 and 3 |
| GEMM_OP (12) | 3 / 4 | `A, B, C` / `A, B, bias, C` | index **2**, before the output |
| LINEAR_OP (14) | 3 / 4 | `A, B, C` / `A, B, bias, C` | index **2**, before the output |

**RMS_NORM puts gamma before the output; LAYER_NORM puts it after.** This is an
inconsistency in the current implementation, not a design decision. A compiler
emitting both will get one of them wrong unless it reads this table.

Proposal for version 1.0: move LAYER_NORM to `A, gamma, beta, C`, so that every
kernel ends with its output buffer. This is a breaking change to one op id that
no emitted program uses today, so the cost is near zero now and grows later.
**Needs a decision — see O10.**

### 5.2 Scalar kinds

Not every `LAUNCH` scalar is a dimension. The runtime keeps one **signature row per op_id**
(`KERNEL_TABLE` in `hal/emunpu_device.cpp`) that names each scalar position's kind, and checks
the range that kind allows. A blanket rule over all scalars is wrong: SOFTMAX's `log_softmax`
is legitimately `0`, while MATMUL's `M` never is.

| Kind | Allowed values | Used by today | Why |
|---|---|---|---|
| `DIM` | `> 0` | every scalar of op ids 0–4, 6, 9–14 that is a count or dimension (`M`, `K`, `N`, `rows`, `width`, `count`, …) | A count or a dimension. A zero-size tensor cannot be allocated (R1), so a zero is a lowering bug. |
| `FLAG` | `0` or `1` | `log_softmax` (op id 5); `transpose_b`/`fuse_relu` (op id 12); `transpose_b`/`has_activation` (op id 14) | A mode selector. Both values are meaningful. |
| `PARAM` | any `int`, negative allowed | `bcast_period` (op id 8) | A tuning value whose common/default case is `0` — unlike `DIM`, which rejects `0`. `VECTOR_OP`'s `bcast_period = 0` means "no broadcast, equal shape" (the usual case), so `DIM` would have wrongly rejected the normal call — the same mistake `log_softmax`/`ACT_RELU` made, a fourth time. |
| `ENUM` | `0` to `count-1`, where `count` is declared per scalar position | `kind` (op ids 7, 14 — 24 activation kinds); `kind` (op id 8 — 9 element-wise kinds); `kind` (op id 9 — 7 reduce kinds) | Selects one of a fixed, kernel-specific set of kinds. `DIM` would wrongly reject kind `0` (e.g. `ACT_RELU = 0`, `EW_ADD = 0`, `REDUCE_SUM = 0`), the same mistake the old blanket zero-rule made with `log_softmax`. The valid count travels with the scalar position (`ScalarSpec::enum_count` in `hal/emunpu_device.h`), since it differs per kernel. |
| `FLOAT_BITS` | any 32-bit pattern | `alpha_bits, beta_bits` (op ids 7, 14); `eps_bits` (op ids 4, 13) | Carries a `float`'s raw bits inside an `int` scalar — not a numeric value. The emitter does `memcpy(&bits, &my_float, 4)`; the device does `memcpy(&my_float, &bits, 4)` to recover the exact value, then widens to `double` before calling into emunpu. A C-style cast (`(int)my_float`) would be wrong here — it converts the *value* (truncates), destroying the float; `memcpy` only relocates bytes. `0` is the correct literal for "pass `0.0f`" (all-zero bytes decode to `0.0f` exactly), which is why kinds that ignore alpha/beta still pass literal `0`s for those scalars. |

**Adding a kernel.** Add one row to `KERNEL_TABLE` naming the buffer-count range and the kind of
each scalar, then write its `do_*` body. The generic check in `dispatch` needs no change, and the
`do_*` body does not repeat the count checks — the table has already guaranteed them.

**Non-integer tuning values — implemented.** Every `LAUNCH` argument is an `int`, so a float
constant such as RMS_NORM's `eps` travels as a `FLOAT_BITS` scalar: the compiler emits the
float's 32-bit pattern as an `int`, and the device `memcpy`s it back. The format stays
integer-only. This is live for `eps` (op ids 4, 13) and `alpha`/`beta` (op ids 7, 14).

**The runtime cannot validate a `FLOAT_BITS` scalar, and the compiler must not expect it to.**
Every 32-bit pattern is a valid float, so there is nothing to reject. The emitter is the only
place the mistake is visible:

| Emitted | Device reads | Note |
|---|---|---|
| `897988541` | `1e-6` | correct |
| `0` | `0.0` | correct literal for "pass 0.0f" |
| `1` | `1.4e-45` | almost certainly a bug — an `int` leaked in |
| `925353388` | `1e-5` | correct for 1e-5; a common off-by-ten against 1e-6 |

An emitter should build these with a `memcpy`-based helper and never type the integer by hand.
A C-style cast (`(int)my_float`) is wrong: it converts the *value* and destroys the float.

**Where each `LAUNCH` rule is checked.** The split follows D7: a device-independent fact is
checked in the verifier, a kernel-specific fact in the device.

| Checked | Where | Why there |
|---|---|---|
| Arity ≥ 2; every argument is a VALUE | verifier | True of `LAUNCH` itself, whatever the kernel. |
| `op_id`, `n_buf`, every buffer id, `n_scalar` are not negative | verifier | Structural. No kernel can make a negative count or id meaningful. |
| Total equals `2 + n_buf + 1 + n_scalar` | device | Needs `n_buf` and `n_scalar` resolved, including `@N`. |
| Buffer count is in the kernel's range | device | Needs the signature row. |
| Each scalar's range, by its kind | device | Needs the signature row: which position is a `DIM`, a `FLAG` or a `PARAM`. |

The verifier deliberately does **not** check the trailing scalars. Their valid range depends on
the kernel, and the signature table that knows this is emunpu-specific, while the verifier is
device-independent. A new op_id therefore needs no verifier change — only a table row.

## 6. Rules the compiler must follow

| # | Rule | Status | Reason |
|---|---|---|---|
| R1 | An `ALLOC` size is greater than 0 and is a multiple of 4. | implemented | emunpu stores every buffer as fp32. |
| R2 | A copy size **equals** the declared slot size. A partial copy is an error. | implemented | Keeps the binding simple. Partial copies come later, with copy offsets for tiling. |
| R3 | A copy size is not larger than the buffer size. | implemented | Stops a copy past the end of a buffer. |
| R4 | A LAUNCH reads and writes only inside its buffers. For example, for MATMUL: `M·K·4 ≤ size(A)`, `K·N·4 ≤ size(B)`, `M·N·4 ≤ size(C)`. | implemented | The device does not stop a kernel that writes past a buffer. The runtime checks every buffer before each launch. |
| R5 | Do not use a buffer after `FREE`, and do not free it twice. | implemented | The runtime rejects it. |
| R6 | Free every buffer before `EOF`. | open (D12) | Device memory is limited (256 MB on emunpu). |
| R7 | Every jump target is a valid instruction number. | implemented | The runtime rejects an out-of-range target. |
| R8 | Do not use `@N` on an id operand. | implemented | See [Operands](#3-operands). |
| R9 | A register is set before it is read. | implemented | The runtime rejects a read of an unset register. |
| R10 | `EOF` is the last instruction. | implemented | Ends the program clearly. |
| R11 | The file starts with `.version 1`, then the header, then the instructions. | implemented | The runtime checks the format version before it reads anything else. |
| R12 | Every declared input is read by a `COPY_H2D`. Every declared output is written by a `COPY_D2H`. The runtime checks this at `EOF`, so it also sees slots that use `@N`. | implemented | An unused declaration usually means a lowering bug. |
| R13 | No `LAUNCH` argument is negative. Every `LAUNCH` scalar obeys the range of its **kind**: a `DIM` is at least 1, a `FLAG` is 0 or 1, a `PARAM` is any value. See [Scalar kinds](#52-scalar-kinds). | implemented | A zero-size tensor cannot be allocated (R1), so a zero `DIM` is almost always a lowering bug. A `FLAG` is a mode, so 0 is valid. The verifier checks literals; the run checks `@N` values against the op's signature row. |
| R14 | `ADD` must not overflow or underflow an `int`. The runtime rejects the instruction and does not write the register. | implemented | A register holds a byte offset. A wrapped offset becomes a large negative number, and a `VIEW` built on it would address outside its buffer. |
| R15 | A `VIEW` offset is 0 or greater, its length is greater than 0, and `offset + length` is not past the end of the base. | implemented | A view that reaches past its base would read or write another buffer's bytes. |
| R16 | A `VIEW` offset and length are both multiples of 4. | implemented | emunpu stores every buffer as fp32. A view must not split a float. |
| R17 | Free every view of a buffer before you free the buffer. | implemented | Freeing the base first returns its bytes to the allocator while a live handle still names them. |
| R18 | A view counts against the live-handle limit, the same as a buffer. | implemented | emunpu keeps buffers and views in one descriptor table of 1024 entries. |

## 7. Limits

| Limit | Value | Status |
|---|---|---|
| Registers | ids 0 to 1023 | implemented |
| Input slots | 0 to 255 | implemented |
| Output slots | 0 to 255 | implemented |
| Live handles, buffers **and** views together | 4096 (or the device's cap, if lower; emunpu: 1024) | implemented |
| Single `ALLOC` | 256 MB (emunpu device memory) | implemented (by the device) |
| Total live device memory | 256 MB | implemented (by the device) |
| Instructions run in one program | 100,000,000 | implemented |
| Operand value | signed 32-bit | implemented |

If a model needs a larger limit, tell the runtime team. The limits are configuration values, not fixed design.

## 8. What the runtime guarantees

- The runtime stops at the first error. It does not read outputs after an error.
- Each error has a message and the line number in the bytecode file.
- The program exits with a non-zero code on error.
- An error is reported, not a crash, for any input that breaks the rules in [§6](#6-rules-the-compiler-must-follow) and that the runtime checks.
- When the planned load-time checks are done, an error that is visible in the file text is reported before any device work starts.

## 9. Open items

These need a decision from both teams before version 1.0.

| # | Question | Runtime proposal |
|---|---|---|
| O1 | Header format | **Proposed (§2):** `.input <slot> <bytes> <name>` and `.output <slot> <bytes> <name>`. Add dtype and shape later. |
| O2 | Buffer ids | Ids by `ALLOC` order (as today). Later, possibly `ALLOC <reg> <size>`, with the id put in a register (as in IREE). |
| O3 | Who frees buffers | The compiler emits every `FREE`. The runtime reports leaks (strict in tests). |
| O4 | Who tiles a large tensor | The compiler plans tiles and memory. The runtime gives offset copies and checks. |
| O5 | Text or binary bytecode | Text until the pipeline runs end to end. Binary later, if load time matters. |
| O6 | The downsized Llama-3 configuration | Needed to set the limits and the operator list. |
| O7 | Version line | **Proposed (§2):** `.version 1` is the first line. The runtime rejects any other version. |
| O8 | Which weight goes in each slot | **Proposed (§2):** the name is on each header line, for example `.input 3 1048576 layers.0.wq`. A separate manifest was rejected: two files can disagree. |
| O10 | LAYER_NORM's buffer order differs from RMS_NORM's (§5.1): gamma sits after the output, not before. | **Proposed:** change LAYER_NORM to `A, gamma, beta, C` so every kernel ends with its output. No emitted program uses LAYER_NORM today, so the change is free now and costly later. Needs the compiler team's agreement before 1.0. |
| O9 | One op id per activation, or one `ACTIVATION` op id with the kind as a scalar? | **Decided 2026-11-21: one shared `ACTIVATION` op id** (op id 7) taking `count, kind, alpha_bits, beta_bits` as scalars, `kind` a new `ENUM` scalar range-checked against the 24 kinds `emunpu_activation` supports, `alpha_bits`/`beta_bits` a new `FLOAT_BITS` scalar kind always present (kinds that ignore them pass the bits of `0.0f`). Adds every activation at once instead of one op id each. RELU keeps op id 2 and its own LAUNCH shape (`count` only), but `do_relu` is now a thin wrapper around the same `emunpu_activation` call ACTIVATION uses (`kind` fixed to RELU, `alpha`/`beta` defaulted to `0.0` instead of read from `args`) — one implementation, two LAUNCH spellings, not two code paths. The signature row, dispatch wiring and `do_activation`'s body (including the `FLOAT_BITS` encode/decode) are fully implemented. |

## 10. Example

A program that adds two vectors of 4 floats. The header is described in [§2](#2-header-version-inputs-and-outputs).

```
.version 1
.input  0 16 a
.input  1 16 b
.output 0 16 c

ALLOC 16              // 0: buffer 0 (a)
ALLOC 16              // 1: buffer 1 (b)
ALLOC 16              // 2: buffer 2 (c)
COPY_H2D 0 0 16       // 3
COPY_H2D 1 1 16       // 4
LAUNCH 1 3 0 1 2 1 4  // 5: VEC_ADD, c = a + b, 4 elements
COPY_D2H 0 2 16       // 6
FREE 0                // 7
FREE 1                // 8
FREE 2                // 9
EOF                   // 10
```
