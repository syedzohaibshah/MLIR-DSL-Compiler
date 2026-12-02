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

#endif // TLDR_OPS
