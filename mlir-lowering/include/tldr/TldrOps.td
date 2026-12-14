#ifndef TLDR_OPS
#define TLDR_OPS

include "tldr/TldrDialect.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/IR/BuiltinTypes.td"
include "mlir/IR/CommonTypeConstraints.td"

// LAUNCH op_id 2 (RELU). count is the input's element count at lowering
// time; there is no scalar for it here, it's recovered from the tensor type.
def Tldr_ReluOp : Tldr_Op<"relu", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Elementwise ReLU. Maps to LAUNCH op_id 2 (RELU).";
  let arguments = (ins RankedTensorOf<[F32]>:$input);
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

// LAUNCH op_id 5 (SOFTMAX). axis is the DSL's normalization axis, kept
// honestly here even though the runtime's SOFTMAX kernel can only ever
// normalize the last axis of a rank-2 (rows, width) buffer -- tldr-export
// is where that hardware limit gets enforced, not here.
def Tldr_SoftmaxOp : Tldr_Op<"softmax", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Softmax over one axis of a rank-2 tensor. Maps to LAUNCH op_id 5 (SOFTMAX).";
  let arguments = (ins
    RankedTensorOf<[F32]>:$input,
    I64Attr:$axis
  );
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
  let hasVerifier = 1;
}

// LAUNCH op_id 0 (MATMUL) deliberately has no op here. linalg.matmul
// already means exactly this -- two rank-2 f32 tensors in, one out, same
// shape rules -- so the importer emits that directly instead of a
// redundant tldr op. See mlir-lowering/test/smoke.mlir.

// Elementwise add/mul also have no op here, same reasoning: arith.addf and
// arith.mulf over tensors already mean exactly LAUNCH op_id 1 (VEC_ADD) and
// op_id 8 (VECTOR_OP, kind=MUL). tldr-export lowers those arith ops
// directly instead of reinventing them.

// LAUNCH op_id 4 (RMS_NORM). gamma is optional -- the runtime picks its
// meaning from n_buf (2 skips it, 3 applies it), so it's an optional
// operand here rather than a second op or a bool attribute.
def Tldr_RmsNormOp : Tldr_Op<"rmsnorm", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "RMS norm over the last axis of a rank-2 tensor. Maps to LAUNCH op_id 4 (RMS_NORM).";
  let arguments = (ins
    RankedTensorOf<[F32]>:$input,
    Optional<RankedTensorOf<[F32]>>:$gamma,
    F32Attr:$eps
  );
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$input (`,` $gamma^)? attr-dict `:` "
                        "type($input) (`,` type($gamma)^)?";
  let hasVerifier = 1;
}

// LAUNCH op_id 7 (ACTIVATION), kind fixed to SILU (8). SiLU has no
// dedicated op_id of its own the way RELU does -- it's one of the 24 kinds
// behind the shared ACTIVATION op, so this op's lowering supplies that
// kind itself rather than reading it from anywhere.
def Tldr_SiluOp : Tldr_Op<"silu", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Elementwise SiLU (x * sigmoid(x)). Maps to LAUNCH op_id 7 (ACTIVATION), kind=SILU.";
  let arguments = (ins RankedTensorOf<[F32]>:$input);
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

// LAUNCH op_id 15 (GATHER_OP). Buffer order is `table, indices, result` --
// the opposite of the DSL's `embedding(ids, weights)` builtin order, which
// tldr-import swaps at the call site, not here.
def Tldr_GatherOp : Tldr_Op<"gather", [Pure]> {
  let summary = "Embedding lookup: result[i,:] = table[indices[i],:]. Maps to LAUNCH op_id 15 (GATHER_OP).";
  let arguments = (ins
    RankedTensorOf<[F32]>:$table,
    RankedTensorOf<[F32]>:$indices
  );
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$table `,` $indices attr-dict `:` "
                        "type($table) `,` type($indices) `->` type($result)";
  let hasVerifier = 1;
}

// mha_attention(Q, K, V, num_heads, causal). There is no fused attention
// kernel on emunpu, so this op expands in tldr-export into several LAUNCH
// lines (QK^T, scale, optional causal mask, softmax, then a matmul with V)
// instead of one. num_heads must be 1 when this lowers: Q/K/V here are
// already one head's worth. The runtime's VIEW instruction (a contiguous
// byte-range handle) now exists, but it does not help this op directly --
// a per-head slice of a *packed* [seq, hidden] activation is a column
// slice of row-major storage, not a contiguous range. VIEW does help one
// step upstream of this op: see Tldr_HeadSliceOp, for weights packed
// along their leading dimension.
def Tldr_MhaAttentionOp : Tldr_Op<"mha_attention", [Pure, AllTypesMatch<["query", "key", "value", "result"]>]> {
  let summary = "Scaled dot-product attention, optionally causal.";
  let arguments = (ins
    RankedTensorOf<[F32]>:$query,
    RankedTensorOf<[F32]>:$key,
    RankedTensorOf<[F32]>:$value,
    I64Attr:$num_heads,
    BoolAttr:$causal
  );
  let results = (outs RankedTensorOf<[F32]>:$result);
  let assemblyFormat = "$query `,` $key `,` $value attr-dict `:` type($query)";
  let hasVerifier = 1;
}

// Slices out one head's block from a tensor packed along its leading
// dimension: $packed is [num_heads, ...], $result is $packed's trailing
// dims. Maps to the runtime's VIEW instruction -- a leading-dimension
// slice of row-major storage is the one slice shape that is a single
// contiguous byte range, which is all VIEW can name. A slice along any
// other dimension is not contiguous and has no op here; see
// Tldr_MhaAttentionOp's note on why that rules out slicing packed Q/K/V
// activations the same way.
def Tldr_HeadSliceOp : Tldr_Op<"head_slice", [Pure]> {
  let summary = "Slice one head's block from a leading-dimension-packed tensor. Maps to the VIEW instruction.";
  let arguments = (ins
    AnyRankedTensor:$packed,
    I64Attr:$head
  );
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$packed attr-dict `:` type($packed) `->` type($result)";
  let hasVerifier = 1;
}

#endif // TLDR_OPS
