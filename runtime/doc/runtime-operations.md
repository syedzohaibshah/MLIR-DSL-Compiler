# Runtime operations: what emunpu gives us, what is wired, what is left

Moved out of `PROGRESS.md` (which was growing too large and mixing a dated changelog with a
living reference) on 2026-11-28. This file is the living reference for **operation status** —
update it in place as operations are added, not by appending dated entries. For the history of
*how* a given operation got wired (bugs found, fixes applied), see `PROGRESS.md`'s dated log.

emunpu's compute surface is read from `emunpu-sim/include/emunpu/device.h`. 18 real device calls
exist there (not counting `emunpu_window_output`, a geometry helper, not a kernel).

## A. Wired (16 op_ids, covering 12 of emunpu's compute calls)

| op_id | Name | emunpu call(s) | Buffers | Scalars | What it computes | Limitations / known issues |
|---|---|---|---|---|---|---|
| 0 | MATMUL | `emunpu_matmul` | A, B, C | M, N, K | `C[M×N] = A[M×K] · B[K×N]` | `transpose_b` exists in the underlying call but this op always passes `0`. Use GEMM_OP (12) for real transpose support. |
| 1 | VEC_ADD | `emunpu_vector_op` + `EW_ADD` | A, B, C | count | `C[i] = A[i] + B[i]` | One kind of a 9-kind call, kept as its own op_id for history/CUDA-path compatibility. Not a duplicate of VECTOR_OP (8). |
| 2 | RELU | `emunpu_activation` + `ACT_RELU` | A, C | count | `C[i] = max(0, A[i])` | Forwards into the same path ACTIVATION (7) uses, `kind` fixed instead of read from args. Not a duplicate implementation. |
| 3 | BIAS_ADD | `emunpu_vector_op` + `EW_ADD` + bcast | A, bias, C | count, out_features | `C[i] = A[i] + bias[i mod out_features]` | Same call as VEC_ADD, broadcast period set to `out_features`. |
| 4 | RMS_NORM | `emunpu_rmsnorm` | A, C *or* A, gamma, C | rows, width, eps_bits | `C[r][i] = A[r][i] / sqrt(mean(A[r]²) + eps) * gamma[i]` | `eps_bits` is a `FLOAT_BITS` scalar (fixed 2026-11-26; was hardcoded `1e-5` before). Optional gamma via `num_buffers` (2 or 3). |
| 5 | SOFTMAX | `emunpu_softmax` | A, C | rows, width, log_softmax | Row-wise softmax, `log_softmax=1` gives log-softmax | None known. |
| 6 | TRANSPOSE | `emunpu_transpose` | A, C | rows, cols | `C[cols×rows] = transpose(A[rows×cols])` | None known. |
| 7 | ACTIVATION | `emunpu_activation`, all 24 kinds | A, C | count, kind, alpha_bits, beta_bits | `C[i] = act(A[i], alpha, beta)` | `kind` is `ENUM(24)`. `alpha`/`beta` always present as `FLOAT_BITS`, only consumed by `LEAKY_RELU`/`ELU`(alpha)/`CLAMP`(both). |
| 8 | VECTOR_OP | `emunpu_vector_op`, all 9 kinds | A, C *or* A, B, C | count, kind, bcast_period | `C[i]=ew(A[i],B[i])` (binary) or `C[i]=ew(A[i])` (unary) | `kind` is `ENUM(9)`; `n_buf` 2 (unary: RELU, COPY) or 3 (binary), cross-checked via `emunpu_ew_is_binary(kind)`. `bcast_period` is `PARAM` (0 = no broadcast). A negative `bcast_period` reinterprets as a huge `uint32_t` on assignment — not rejected at the scalar-kind level, but the resulting huge value is caught by `requireElements` on B (not a silent pass-through). |
| 9 | REDUCE_OP | `emunpu_reduce`, 7 kinds | A, C | rows, width, kind | `C[r] = reduce(A[r])`, one value per row | `kind` is `ENUM(7)` (SUM, MAX, MIN, MEAN, PROD, ARGMAX, ARGMIN). ARGMAX/ARGMIN store an integer row-index through the same fp32-typed `C` buffer every other kind uses — exact for realistic row widths (float holds integers exactly up to 2^24), but shares the dtype gap tracked under GATHER below. |
| 10 | MATVEC_OP | `emunpu_matvec` | A, X, Y | M, K | `Y[M] = A[M×K] · X[K]` | None known. |
| 11 | FMA_OP | `emunpu_fma` | A, B, C | count | `C[i] = A[i]*B[i] + C[i]`, in-place | Purely elementwise flat run, not matrix-aware. First kernel whose output (`C`) is also read as input. **Open issue:** nothing tracks whether `C` was ever uploaded to before the LAUNCH — an uninitialized `C` is silently accumulated onto rather than rejected (no "buffer initialized" bit exists in `buffer_table`). |
| 12 | GEMM_OP | `emunpu_gemm` (internally: `emunpu_matmul` + `EW_ADD` + `EW_RELU`) | A, B, C *or* A, B, bias, C | M, K, N, transpose_b, fuse_relu | `C = relu?(A*B + bias)` | Bias broadcasts per output column, `n_buf=3` skips it. Real `transpose_b` support — the first op to expose it. |
| 13 | LAYER_NORM | `emunpu_layernorm` | A, C *or* A, C, gamma *or* A, C, gamma, beta | rows, width, eps_bits | `C[r][i] = (A[r][i]-mean(A[r]))/sqrt(var(A[r])+eps)*gamma[i]+beta[i]` | `n_buf=3` means gamma **only** (beta stays 0); `n_buf=4` applies both. No `n_buf=3` form for "beta only, no gamma" — not needed for Llama-3 (uses RMS norm, not LAYERNORM). `eps_bits` is `FLOAT_BITS` (fixed 2026-11-26). |
| 14 | LINEAR_OP | `emunpu_linear` (= GEMM generalized) | A, B, C *or* A, B, bias, C | M, K, N, transpose_b, has_activation, kind, alpha_bits, beta_bits | `C = act?(A*B + bias)`, any of the 24 ACTIVATION kinds as the epilogue | `has_activation=0` passes `nullptr` for emunpu's `act` struct; `=1` builds `{kind,alpha,beta}` from the trailing 3 scalars. Scalar order is `M,K,N`, matching GEMM/MATMUL (fixed 2026-11-26; was `M,N,K`, a trap for hand-written bytecode even though internally consistent). |
| 15 | GATHER_OP | `emunpu_gather` | table, indices, C | table_rows, count, width | `C[i,:] = table[indices[i],:]` for `count` rows — embedding lookup | **Indices live in an fp32 buffer** (patch P14) because `ALLOC` has no dtype yet. Write them as float **values** (`(float)2`), never as `floatBits(2)` — emunpu loads each index numerically, so the bit-pattern form gives a denormal and selects row 0. An out-of-range index is caught by emunpu and reported as "index out of range"; a **non-integral index (`2.7f`) is silently truncated** and is not detectable without reading the buffer back. Exact for indices below 2^24, far above any realistic vocab. Resolves when D2 gives `ALLOC` a real dtype. |

(The CUDA path has its own separate 4-kernel table — `vec_mm_Kernel`, `vec_add_Kernel`,
`relu_Kernel`, `bias_add_Kernel`, matching op_ids 0–3. Code-complete, not verified — no CUDA on
this Mac.)

## B. Not wired — the remaining emunpu surface

| emunpu call | What it gives us | Status | Why it's not wired |
|---|---|---|---|
| `emunpu_matmul_scheduled` | Matmul replaying a compiler-supplied tile schedule | **Not needed, not trivial either way** | Takes `const emunpu_gemm_tile_t* tiles, uint32_t tile_count` — a compiler-authored tile grid, one struct per 16×16×16 tile. Our bytecode's flat-int-scalar-list LAUNCH format has no way to encode an array of structs today, so wiring it is a bytecode-format change, not a one-line `do_*` body. Skipped on scope grounds regardless (CLAUDE.md §2.3: no manual tiling in scope), not difficulty: nothing in the DSL→MLIR pipeline emits a tile schedule, and plain `emunpu_matmul`/`emunpu_gemm` already tile internally (see `simulator.md` §8 for the two kinds of tiling). |
| `emunpu_convert` | Convert between dtypes | **Blocked on dtype (D2/B3)** | Its entire purpose is converting *between* dtypes. Meaningless while `allocate()` hardcodes every buffer to `EMUNPU_DT_FP32`. |
| `emunpu_pool2d` | 2D pooling | **Not needed, not trivial to add either** | Convolution-network operation. Llama-3 is a transformer, uses none of it. Wiring it is no harder than GEMM mechanically (similar-shaped signature), but out of scope per CLAUDE.md §2.3 ("support for all AI/ML operators" is explicitly excluded). |
| `emunpu_im2col` | im2col unfold for convolution | **Not needed** | Same as above — a strict sub-piece of conv2d. |
| `emunpu_conv2d` | 2D convolution | **Not needed, mechanically straightforward if ever wanted** | Same scope reasoning as pool2d/im2col. Of the three, this is the only one worth it if "full emunpu coverage" is ever wanted as a robustness talking point, since pool2d/im2col are subsets of what conv2d already exercises. Pure scope call, not a technical blocker — flagging for the team to decide, not deciding it here. |

### `emunpu_gather` — wired as op id 15 on 2026-11-30 (kept for the P14 reasoning)

**What it is:** embedding-table lookup. `emunpu_gather(device, stream, c, table, indices,
table_rows, count, width)` computes `c[i, :] = table[indices[i], :]` for `count` indices,
bounds-checked against `table_rows`. For Llama-3 this is the token-embedding step: `table` =
`[vocab_size, hidden_dim]` embedding matrix, `indices` = token IDs, `c` = the gathered rows.

**It is NOT blocked on dtype. Corrected 2026-11-30 after reading one layer deeper than before.**

An earlier version of this section claimed gather was hard-blocked on D2. That was wrong. The
reasoning stopped at `emunpu_exec_gather` (`emunpu-sim/src/device.c:786-823`), which pulls the
indices tensor's dtype off its descriptor and uses `emunpu_dtype_size(b_dt)` for the stride —
from which it was *assumed* the index bytes get bitwise-reinterpreted per that dtype. Reading the
actual execution, `emunpu_core_gather` (`emunpu-sim/src/core.c:788-829`), shows otherwise:

```c
for (uint32_t i = 0; i < count; ++i) {
  double raw = emunpu_dtype_load(B, i, in->b_dtype);   // loaded as a VALUE, widened to double
  if (raw < 0.0 || raw >= (double)table_rows)
    return EMUNPU_ERROR_OUT_OF_RANGE;                  // range-checked numerically
  const uint8_t* src = A + (uint64_t)raw * a_stride;   // truncated to an integer row index
  ...
}
```

The index is a **numeric value**, never a bit pattern. So an fp32-tagged buffer holding the
genuine float `5.0f` loads as `5.0`, passes the bounds check, and selects row 5 — correct.

**The working workaround, and how it differs from the earlier `FLOAT_BITS` trick:**

| Approach | What goes in the buffer | Result |
|---|---|---|
| Bit-pattern cast (`memcpy` int→float, what `FLOAT_BITS` scalars do) | raw bits of int `5` = `7e-45` | **Broken** — a denormal, truncates to row 0 |
| **Value cast** (`(float)5`, an ordinary C conversion) | `5.0f` | **Works** — loads as `5.0`, selects row 5 |

These are opposite operations and only the second one applies here. `FLOAT_BITS` is a bit-pattern
trick and is correct for scalars because *our own code* decodes it back before the emunpu call.
Gather needs the plain value conversion instead, because emunpu itself reads the number.

**Tracked as patch P14 in `personal-doc/issues.md`.** Limits worth knowing:

- **Exactness ceiling 2^24** (16,777,216) — fp32 represents integers exactly below this. Llama-3's
  vocab is ~128,256, so this is not a practical constraint, even for the real model.
- **The dtype tag is still a lie.** The buffer says fp32 and carries token indices. Nothing
  enforces whole-number values, so a stray `5.7f` silently becomes row 5 by truncation. `do_gather`
  should reject non-integral index values explicitly rather than let emunpu truncate them.
- **It does not generalize.** This works only because gather's index path is value-based.
  `emunpu_convert` is still genuinely dtype-blocked — reinterpreting between dtypes is its entire
  purpose, which a lying tag defeats.
- **It is a stopgap, not a replacement for D2.** fp16/bf16/int8 weights still need real dtype
  support. This unblocks gather specifically and nothing else.

### RoPE, KV-cache update, batched (per-head) attention matmul

These three are not missing *kernels* — no new op_id or `do_*` body would fix them. All three are
blocked on the same missing primitive: **a way to address a slice of a buffer** (`offset, length`)
instead of always meaning the whole buffer, start to finish.

| Operation | What it needs that we don't have |
|---|---|
| RoPE | No emunpu call exists for it at all — **and it cannot be assembled from the ops we have** (checked 2026-12-02). Every one of `emunpu_vector_op`'s 9 kinds is *positionwise*: output element `i` reads input element `i`. RoPE's `x'[2i] = x[2i]·cos - x[2i+1]·sin` reads a **different** element, which is an element-level permutation. `emunpu_fma` is positionwise too, and `emunpu_gather` copies whole rows, not elements within a row. So RoPE needs a new op id and a new `do_*` body, not a clever combination. Offset addressing would make a per-head/per-pair decomposition *possible*, but a dedicated kernel is far cheaper than emulating a swap. |
| KV-cache update | Needs to **write** into the middle of a larger, already-allocated buffer (one new token's K/V, at the row for the current sequence position) without touching the rest of it. No partial/offset write exists — every `COPY_H2D`/`COPY_D2H`/kernel output today is "write/read the whole buffer." |
| Batched matmul (attention) | Each attention head needs a **different slice of both operands** (its own Q and K/V), not the whole tensor. Today's MATMUL/GEMM/LINEAR_OP only ever take one whole buffer per operand. |

**Can we add offset-addressed buffers using emunpu's own APIs? Yes — checked, and the answer is
clear, not provisional.** `emunpu_global_mem_offset(gm, tensor_id, &out_offset)`
(`global_mem.h:108`) returns a tensor's byte offset in the shared arena, and
`emunpu_global_mem_at(gm, offset, required_bytes)` (`global_mem.h:103`) returns a raw host
pointer at an arbitrary arena byte offset. More importantly, every `emunpu_command_t` already
carries **per-operand byte offsets** — `cmd->a_byte_offset`, `b_byte_offset`, `c_byte_offset` —
which `emunpu_exec_gather` and `emunpu_exec_act` (`src/device.c:787-823`, `:578-606`) both add to
the resolved tensor base offset before reading/writing. **This is not a hole in emunpu; the
device layer already supports operating at an offset within a tensor's region. The gap is
entirely on our side**: `Device::upload/download/dispatch`, the VM's `TensorSlot`/buffer table,
and the `COPY_*`/`LAUNCH` bytecode operands have no field to carry an offset, so nothing in our
stack ever populates `a_byte_offset` etc. with anything but `0`.

**What it would take to fix on our side (not started, no design decided yet):** thread an
`(buffer, offset, length)` triple through `Device::upload/download/dispatch`'s signatures, add a
`byte_offset` field to the VM's `TensorSlot`, extend the `COPY_*` bytecode operands to carry it,
and update the compiler contract (`bytecode-contract.md`) — then our LAUNCH dispatch can populate
`emunpu_command_t`'s existing `*_byte_offset` fields instead of always leaving them `0`. This
touches every layer of the stack, not just one kernel's `do_*` body — it is the single largest
remaining change in the whole runtime, bigger than every kernel added so far combined. No open
question remains about whether emunpu supports it at the device layer; the work left is entirely
ours.

**Why delayed, not abandoned:** every kernel in section A was additive — one row, one body, no
existing contract change. This one isn't, so it is worth doing as its own deliberate step rather
than folding into "add the next operator."

## C. Next step

**Confirmed by running it (2026-12-02).** A complete down-sized Llama-3 forward pass now runs:
`runtime/down-sized-llama3-explained/llama_step5.txt`, 59 `LAUNCH` lines, 91 buffers, 32 input
slots, sequence length 3 with a causal mask. The earlier prediction that "nothing in the
operator table blocks writing a teardown bytecode file" held — no kernel work was needed.

**8 of the 16 op ids are now proven end to end** (not just unit-tested): 1 VEC_ADD, 4 RMS_NORM,
5 SOFTMAX, 7 ACTIVATION, 8 VECTOR_OP, 12 GEMM_OP, 14 LINEAR_OP, 15 GATHER_OP. See
`bytecode-contract.md` §5.0 for the full proven/unproven split. The other 8 are available but
have only hand-written tests behind them, so the first compiler to emit one should expect to be
its first real user.

**What G2 actually cost, measured.** It did not block the forward pass — it was worked around by
cutting the Q/K/V weights by columns and W_o by rows on the host, which is exact (column split
is bit-identical; row-split-plus-sum has max error 2.4e-07). The cost is **input slots**:
`4 x n_heads x n_layers` instead of `4 x n_layers`. At our 2x2 that is 16 weight slots instead
of 8. At the notebook's 8 heads x 8 layers it is 256 instead of 32. The workaround scales badly
but does not fail.

**What G2 still blocks outright:** the KV cache (needs a device-side write into the middle of an
existing buffer — the host cannot pre-cut data that the device produces), and any fp16/int8
weight packing. RoPE is blocked on a missing *kernel*, which is a separate problem; see the
corrected row above.

**D2 (dtype in `ALLOC`)** stays on the roadmap but is not on the critical path. It is required for
`emunpu_convert` and for fp16/bf16/int8 weights, and it would retire patch P14 (gather's fp32
index buffer). It is a **bytecode format change** touching the parser, verifier, contract, and
every existing test file — scope it as its own deliberate step
(`personal-doc/dtype-plan.md` has the 9-file touch list and order).
