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

#endif // TLDR_OPS
