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
