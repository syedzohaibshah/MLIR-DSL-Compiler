#include "tldr/TldrOps.h"

#define GET_OP_CLASSES
#include "tldr/TldrOps.cpp.inc"

using namespace tldr;
using namespace mlir;

LogicalResult SoftmaxOp::verify() {
  auto type = llvm::cast<RankedTensorType>(getInput().getType());
  if (type.getRank() != 2)
    return emitOpError("expects a rank-2 tensor (rows x width); got rank ")
           << type.getRank();
  int64_t axis = getAxis();
  if (axis < 0 || axis >= type.getRank())
    return emitOpError("axis ") << axis << " is out of range for rank "
                                 << type.getRank();
  return success();
}

LogicalResult RmsNormOp::verify() {
  auto type = llvm::cast<RankedTensorType>(getInput().getType());
  if (type.getRank() != 2)
    return emitOpError("expects a rank-2 tensor (rows x width); got rank ")
           << type.getRank();
  if (Value gamma = getGamma()) {
    auto gammaType = llvm::cast<RankedTensorType>(gamma.getType());
    if (gammaType.getRank() != 1 ||
        gammaType.getDimSize(0) != type.getDimSize(1))
      return emitOpError("gamma must be a rank-1 tensor of size ")
             << type.getDimSize(1) << " (the input's width); got "
             << gammaType;
  }
  return success();
}

LogicalResult GatherOp::verify() {
  auto tableType = llvm::cast<RankedTensorType>(getTable().getType());
  auto indicesType = llvm::cast<RankedTensorType>(getIndices().getType());
  auto resultType = llvm::cast<RankedTensorType>(getResult().getType());
  if (tableType.getRank() != 2)
    return emitOpError("table must be a rank-2 tensor; got rank ")
           << tableType.getRank();
  if (indicesType.getRank() != 1)
    return emitOpError("indices must be a rank-1 tensor; got rank ")
           << indicesType.getRank();
  if (resultType.getRank() != 2 ||
      resultType.getDimSize(0) != indicesType.getDimSize(0) ||
      resultType.getDimSize(1) != tableType.getDimSize(1))
    return emitOpError("result must be ")
           << indicesType.getDimSize(0) << "x" << tableType.getDimSize(1)
           << "; got " << resultType;
  return success();
}

LogicalResult MhaAttentionOp::verify() {
  // AllTypesMatch already guarantees query/key/value/result share a type;
  // only the rank is this op's own rule to check.
  auto qType = llvm::cast<RankedTensorType>(getQuery().getType());
  if (qType.getRank() != 2)
    return emitOpError("expects rank-2 query/key/value tensors; got rank ")
           << qType.getRank();
  if (static_cast<int64_t>(getNumHeads()) < 1)
    return emitOpError("num_heads must be at least 1");
  return success();
}

LogicalResult HeadSliceOp::verify() {
  auto packedType = llvm::cast<RankedTensorType>(getPacked().getType());
  auto resultType = llvm::cast<RankedTensorType>(getResult().getType());
  if (packedType.getRank() != resultType.getRank() + 1)
    return emitOpError("packed must have one more dimension than result; "
                        "got packed rank ")
           << packedType.getRank() << ", result rank "
           << resultType.getRank();
  if (packedType.getShape().drop_front() != resultType.getShape())
    return emitOpError("result must match packed's trailing dimensions; "
                        "got packed ")
           << packedType << ", result " << resultType;
  int64_t head = getHead();
  if (head < 0 || head >= packedType.getDimSize(0))
    return emitOpError("head ") << head << " is out of range for "
                                 << packedType.getDimSize(0) << " heads";
  return success();
}
