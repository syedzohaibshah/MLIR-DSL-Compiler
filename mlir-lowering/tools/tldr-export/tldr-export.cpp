// Emits bytecode-contract.md text from tldr-dialect MLIR. This is the other
// half of the middle: tldr-import goes JSON AST -> MLIR, this tool goes
// MLIR -> the exact text format runtime/bytecode-vm reads.
//
// Deliberately narrow, same spirit as tldr-import: only linalg.matmul,
// arith.addf, arith.mulf, tldr.relu, tldr.softmax, tldr.rmsnorm,
// tldr.silu, tldr.gather, tldr.head_slice and tldr.mha_attention
// (num_heads=1 only) are wired up as LAUNCH-able ops right now. Anything
// else in the function body is a named error, not a guess.

#include "tldr/TldrDialect.h"
#include "tldr/TldrOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Parser/Parser.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/raw_ostream.h"

#include <cstring>
#include <string>
#include <vector>

using namespace mlir;

namespace {

[[noreturn]] void die(const llvm::Twine &message) {
  llvm::errs() << "tldr-export: error: " << message << "\n";
  std::exit(1);
}

int64_t elementSizeBytes(Type elemType) {
  if (elemType.isF32() || elemType.isInteger(32))
    return 4;
  if (elemType.isF64())
    return 8;
  die("unsupported element type for sizing");
}

int64_t byteSizeOf(Type type) {
  auto tensorType = llvm::dyn_cast<RankedTensorType>(type);
  if (!tensorType || !tensorType.hasStaticShape())
    die("tldr-export only supports statically-shaped tensors right now");
  return tensorType.getNumElements() * elementSizeBytes(tensorType.getElementType());
}

struct HeaderSlot {
  int slot;
  int64_t bytes;
  std::string name;
};

// Owns the running program: buffer ids in ALLOC order, the SSA-value -> live
// buffer map, and the plain instruction text (ALLOC/COPY/LAUNCH/FREE/EOF),
// which the runtime numbers by file position -- we never compute indices
// ourselves, there is no control flow here to need them for.
struct Emitter {
  int nextBufferId = 0;
  llvm::DenseMap<Value, int> bufferOf;
  std::vector<std::string> instructions;

  int emitAlloc(int64_t bytes) {
    int id = nextBufferId++;
    instructions.push_back("ALLOC " + std::to_string(bytes));
    return id;
  }

  void emitCopyH2D(int bufferId, int slot, int64_t bytes) {
    instructions.push_back("COPY_H2D " + std::to_string(bufferId) + " " +
                            std::to_string(slot) + " " + std::to_string(bytes));
  }

  void emitCopyD2H(int slot, int bufferId, int64_t bytes) {
    instructions.push_back("COPY_D2H " + std::to_string(slot) + " " +
                            std::to_string(bufferId) + " " + std::to_string(bytes));
  }

  void emitLaunch(const std::string &argsLine) {
    instructions.push_back("LAUNCH " + argsLine);
  }

  void emitFree(int bufferId) {
    instructions.push_back("FREE " + std::to_string(bufferId));
  }

  // VIEW gets the next id, exactly like ALLOC (bytecode-contract.md §4.1) --
  // the VM rejects any other id, so this must stay the same counter.
  int emitView(int baseBufferId, int64_t offsetBytes, int64_t lengthBytes) {
    int id = nextBufferId++;
    instructions.push_back("VIEW " + std::to_string(baseBufferId) + " " +
                            std::to_string(offsetBytes) + " " +
                            std::to_string(lengthBytes));
    return id;
  }
};

int lookupBuffer(const Emitter &emitter, Value v) {
  auto it = emitter.bufferOf.find(v);
  if (it == emitter.bufferOf.end())
    die("internal error: value used before its buffer was ever assigned");
  return it->second;
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    llvm::errs() << "usage: tldr-export <module.mlir>\n";
    return 1;
  }

  MLIRContext context;
  context.getOrLoadDialect<tldr::TldrDialect>();
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<linalg::LinalgDialect>();
  context.getOrLoadDialect<tensor::TensorDialect>();
  context.getOrLoadDialect<arith::ArithDialect>();

  OwningOpRef<ModuleOp> module =
      parseSourceFile<ModuleOp>(argv[1], &context);
  if (!module)
    die(std::string("could not parse '") + argv[1] + "'");

  func::FuncOp funcOp;
  int funcCount = 0;
  for (auto f : module->getOps<func::FuncOp>()) {
    funcOp = f;
    ++funcCount;
  }
  if (funcCount != 1)
    die("tldr-export expects exactly one func.func in the module, found " +
        std::to_string(funcCount));

  Emitter emitter;
  std::vector<HeaderSlot> headerInputs;
  std::vector<HeaderSlot> headerOutputs;

  int nextInputSlot = 0;
  Block &entry = funcOp.getBody().front();
  for (unsigned i = 0; i < entry.getNumArguments(); ++i) {
    auto nameAttr = funcOp.getArgAttrOfType<StringAttr>(i, "tldr.name");
    if (!nameAttr)
      die("argument #" + std::to_string(i) +
          " has no tldr.name attribute -- was this produced by tldr-import?");
    bool isOutput = static_cast<bool>(funcOp.getArgAttr(i, "tldr.output"));
    if (isOutput)
      continue; // output buffers come from whatever op actually produces
                // them, not from an upfront ALLOC for the argument itself.

    Value arg = entry.getArgument(i);
    int64_t bytes = byteSizeOf(arg.getType());
    int slot = nextInputSlot++;
    int bufferId = emitter.emitAlloc(bytes);
    emitter.emitCopyH2D(bufferId, slot, bytes);
    emitter.bufferOf[arg] = bufferId;
    headerInputs.push_back({slot, bytes, nameAttr.str()});
  }

  func::ReturnOp returnOp;
  int attnConstCounter = 0; // disambiguates synthetic input names across
                             // multiple mha_attention calls in one function
  for (Operation &op : entry.without_terminator()) {
    if (llvm::isa<tensor::EmptyOp>(op))
      continue; // linalg.matmul's destination-passing-style "outs" operand
                // is a pure shape placeholder here -- there's no bufferization
                // pass between this and the bytecode, so it never becomes a
                // real buffer; the matmul case below allocates the real one.
    // Maps to the VIEW instruction: a leading-dimension slice of row-major
    // storage is a single contiguous byte range, so this never needs an
    // ALLOC+copy the way every other op here does -- the view just names
    // bytes that already exist in the packed buffer.
    if (auto slice = llvm::dyn_cast<tldr::HeadSliceOp>(op)) {
      auto resultType = llvm::cast<RankedTensorType>(slice.getResult().getType());
      int64_t blockBytes = byteSizeOf(resultType);
      int64_t head = static_cast<int64_t>(slice.getHead());
      int64_t offsetBytes = head * blockBytes;
      int packedBuffer = lookupBuffer(emitter, slice.getPacked());
      int viewBuffer = emitter.emitView(packedBuffer, offsetBytes, blockBytes);
      emitter.bufferOf[slice.getResult()] = viewBuffer;
      continue;
    }
    // LAUNCH op_id 0 (MATMUL). linalg.matmul is "ins(A, B) outs(init)", so
    // operand 2 (init) is that placeholder, never a real buffer -- the
    // output buffer comes from allocating the result type instead.
    if (auto matmul = llvm::dyn_cast<linalg::MatmulOp>(op)) {
      Value a = matmul.getOperand(0);
      Value b = matmul.getOperand(1);
      auto aType = llvm::cast<RankedTensorType>(a.getType());
      auto bType = llvm::cast<RankedTensorType>(b.getType());
      if (aType.getRank() != 2 || bType.getRank() != 2)
        die("tldr-export only supports rank-2 linalg.matmul operands");
      int64_t m = aType.getDimSize(0);
      int64_t k = aType.getDimSize(1);
      if (bType.getDimSize(0) != k)
        die("linalg.matmul operand shapes don't share a K dimension: " +
            std::to_string(k) + " vs " + std::to_string(bType.getDimSize(0)));
      int64_t n = bType.getDimSize(1);
      int aBuffer = lookupBuffer(emitter, a);
      int bBuffer = lookupBuffer(emitter, b);
      int64_t outBytes = byteSizeOf(matmul.getResult(0).getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("0 3 " + std::to_string(aBuffer) + " " +
                          std::to_string(bBuffer) + " " +
                          std::to_string(outputBuffer) + " 3 " +
                          std::to_string(m) + " " + std::to_string(n) + " " +
                          std::to_string(k));
      emitter.bufferOf[matmul.getResult(0)] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 1 (VEC_ADD). arith.addf over tensors already means
    // exactly this, so there's no tldr op for it -- same call matmul made
    // for linalg.matmul.
    if (auto addf = llvm::dyn_cast<arith::AddFOp>(op)) {
      auto type = llvm::dyn_cast<RankedTensorType>(addf.getType());
      if (!type)
        die("tldr-export only lowers arith.addf over tensors, not scalars");
      int64_t count = type.getNumElements();
      int aBuffer = lookupBuffer(emitter, addf.getLhs());
      int bBuffer = lookupBuffer(emitter, addf.getRhs());
      int64_t outBytes = byteSizeOf(type);
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("1 3 " + std::to_string(aBuffer) + " " +
                          std::to_string(bBuffer) + " " +
                          std::to_string(outputBuffer) + " 1 " +
                          std::to_string(count));
      emitter.bufferOf[addf.getResult()] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 8 (VECTOR_OP), kind=MUL (2), bcast_period=0 (no
    // broadcast -- B has the same shape as A). arith.mulf over tensors
    // already means exactly this; there's no dedicated MUL op_id the way
    // VEC_ADD exists for add.
    if (auto mulf = llvm::dyn_cast<arith::MulFOp>(op)) {
      auto type = llvm::dyn_cast<RankedTensorType>(mulf.getType());
      if (!type)
        die("tldr-export only lowers arith.mulf over tensors, not scalars");
      int64_t count = type.getNumElements();
      int aBuffer = lookupBuffer(emitter, mulf.getLhs());
      int bBuffer = lookupBuffer(emitter, mulf.getRhs());
      int64_t outBytes = byteSizeOf(type);
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("8 3 " + std::to_string(aBuffer) + " " +
                          std::to_string(bBuffer) + " " +
                          std::to_string(outputBuffer) + " 3 " +
                          std::to_string(count) + " 2 0");
      emitter.bufferOf[mulf.getResult()] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 4 (RMS_NORM). 2 buffers (A, C) skip gamma; 3
    // (A, gamma, C) apply it -- see do_rms_norm in hal/emunpu_device.cpp.
    // eps travels as the float's raw bits (FLOAT_BITS), not its value --
    // memcpy, not a cast, the same rule bytecode-contract.md states for
    // every FLOAT_BITS scalar.
    if (auto rmsnorm = llvm::dyn_cast<tldr::RmsNormOp>(op)) {
      auto inputType = llvm::cast<RankedTensorType>(rmsnorm.getInput().getType());
      int64_t rows = inputType.getDimSize(0);
      int64_t width = inputType.getDimSize(1);
      int inputBuffer = lookupBuffer(emitter, rmsnorm.getInput());
      float eps = rmsnorm.getEps().convertToFloat();
      int32_t epsBits;
      std::memcpy(&epsBits, &eps, sizeof(float));
      int64_t outBytes = byteSizeOf(rmsnorm.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      std::string line = "4 ";
      if (Value gamma = rmsnorm.getGamma()) {
        int gammaBuffer = lookupBuffer(emitter, gamma);
        line += "3 " + std::to_string(inputBuffer) + " " +
                std::to_string(gammaBuffer) + " " +
                std::to_string(outputBuffer);
      } else {
        line += "2 " + std::to_string(inputBuffer) + " " +
                std::to_string(outputBuffer);
      }
      line += " 3 " + std::to_string(rows) + " " + std::to_string(width) +
              " " + std::to_string(epsBits);
      emitter.emitLaunch(line);
      emitter.bufferOf[rmsnorm.getResult()] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 7 (ACTIVATION), kind=SILU (8). alpha/beta are unused by
    // SiLU but the signature always carries them -- 0 is the bits of
    // 0.0f, the literal bytecode-contract.md says to pass when a kind
    // ignores a FLOAT_BITS scalar.
    if (auto silu = llvm::dyn_cast<tldr::SiluOp>(op)) {
      int inputBuffer = lookupBuffer(emitter, silu.getInput());
      auto inputType = llvm::cast<RankedTensorType>(silu.getInput().getType());
      int64_t count = inputType.getNumElements();
      int64_t outBytes = byteSizeOf(silu.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("7 2 " + std::to_string(inputBuffer) + " " +
                          std::to_string(outputBuffer) + " 4 " +
                          std::to_string(count) + " 8 0 0");
      emitter.bufferOf[silu.getResult()] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 15 (GATHER_OP). Buffers are `table, indices, result`.
    // Indices are a plain fp32 tensor like any other input -- the runtime
    // reads each one as a float *value* (2.0, not a bit pattern), which is
    // a fact about the host-supplied data for that input slot, not
    // something this tool encodes specially.
    if (auto gather = llvm::dyn_cast<tldr::GatherOp>(op)) {
      auto tableType = llvm::cast<RankedTensorType>(gather.getTable().getType());
      auto indicesType = llvm::cast<RankedTensorType>(gather.getIndices().getType());
      int64_t tableRows = tableType.getDimSize(0);
      int64_t width = tableType.getDimSize(1);
      int64_t count = indicesType.getDimSize(0);
      int tableBuffer = lookupBuffer(emitter, gather.getTable());
      int indicesBuffer = lookupBuffer(emitter, gather.getIndices());
      int64_t outBytes = byteSizeOf(gather.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("15 3 " + std::to_string(tableBuffer) + " " +
                          std::to_string(indicesBuffer) + " " +
                          std::to_string(outputBuffer) + " 3 " +
                          std::to_string(tableRows) + " " +
                          std::to_string(count) + " " +
                          std::to_string(width));
      emitter.bufferOf[gather.getResult()] = outputBuffer;
      continue;
    }
    // tldr.mha_attention has no single LAUNCH line -- emunpu has no fused
    // attention kernel, so this expands into the same sequence the proven
    // Llama reference program (down-sized-llama3/llama3_bytecode.txt)
    // uses: Q.Kt (GEMM_OP, transpose_b=1) -> scale (VECTOR_OP mul) ->
    // optional causal mask (VEC_ADD) -> softmax -> matmul with V.
    if (auto attn = llvm::dyn_cast<tldr::MhaAttentionOp>(op)) {
      if (attn.getNumHeads() != 1)
        die("tldr-export only supports num_heads=1 for mha_attention -- "
            "splitting Q/K/V into per-head slices needs a buffer-slice/"
            "offset primitive the runtime does not have yet");
      auto qType = llvm::cast<RankedTensorType>(attn.getQuery().getType());
      int64_t seq = qType.getDimSize(0);
      int64_t hidden = qType.getDimSize(1);
      int qBuffer = lookupBuffer(emitter, attn.getQuery());
      int kBuffer = lookupBuffer(emitter, attn.getKey());
      int vBuffer = lookupBuffer(emitter, attn.getValue());

      // Q.Kt, scaled by 1/sqrt(hidden). GEMM_OP's transpose_b does the
      // transpose internally -- K's buffer (stored as [seq, hidden], same
      // as Q) is never physically transposed.
      int64_t scoresBytes = seq * seq * 4;
      int scoresBuffer = emitter.emitAlloc(scoresBytes);
      emitter.emitLaunch("12 3 " + std::to_string(qBuffer) + " " +
                          std::to_string(kBuffer) + " " +
                          std::to_string(scoresBuffer) + " 5 " +
                          std::to_string(seq) + " " + std::to_string(hidden) +
                          " " + std::to_string(seq) + " 1 0");

      // The scale constant has to live in a device buffer -- there is no
      // LAUNCH scalar form of "multiply by a constant" -- so this
      // introduces a new input slot the host must fill, the same way the
      // proven Llama reference program's "inv" slot does.
      std::string scaleName =
          "attn" + std::to_string(attnConstCounter) + "_scale";
      int scaleSlot = nextInputSlot++;
      int scaleBuffer = emitter.emitAlloc(4);
      emitter.emitCopyH2D(scaleBuffer, scaleSlot, 4);
      headerInputs.push_back({scaleSlot, 4, scaleName});
      int scaledBuffer = emitter.emitAlloc(scoresBytes);
      emitter.emitLaunch("8 3 " + std::to_string(scoresBuffer) + " " +
                          std::to_string(scaleBuffer) + " " +
                          std::to_string(scaledBuffer) + " 3 " +
                          std::to_string(seq * seq) + " 2 1");

      int postMaskBuffer = scaledBuffer;
      if (attn.getCausal()) {
        std::string maskName =
            "attn" + std::to_string(attnConstCounter) + "_mask";
        int maskSlot = nextInputSlot++;
        int maskBuffer = emitter.emitAlloc(scoresBytes);
        emitter.emitCopyH2D(maskBuffer, maskSlot, scoresBytes);
        headerInputs.push_back({maskSlot, scoresBytes, maskName});
        int maskedBuffer = emitter.emitAlloc(scoresBytes);
        emitter.emitLaunch("1 3 " + std::to_string(scaledBuffer) + " " +
                            std::to_string(maskBuffer) + " " +
                            std::to_string(maskedBuffer) + " 1 " +
                            std::to_string(seq * seq));
        postMaskBuffer = maskedBuffer;
      }
      ++attnConstCounter;

      // Softmax over each row of width seq (rows = seq, the query axis).
      int probsBuffer = emitter.emitAlloc(scoresBytes);
      emitter.emitLaunch("5 2 " + std::to_string(postMaskBuffer) + " " +
                          std::to_string(probsBuffer) + " 3 " +
                          std::to_string(seq) + " " + std::to_string(seq) +
                          " 0");

      // probs . V -> context. Plain MATMUL -- already verified above, no
      // transpose needed here.
      int64_t outBytes = byteSizeOf(attn.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("0 3 " + std::to_string(probsBuffer) + " " +
                          std::to_string(vBuffer) + " " +
                          std::to_string(outputBuffer) + " 3 " +
                          std::to_string(seq) + " " + std::to_string(hidden) +
                          " " + std::to_string(seq));
      emitter.bufferOf[attn.getResult()] = outputBuffer;
      continue;
    }
    if (auto relu = llvm::dyn_cast<tldr::ReluOp>(op)) {
      int inputBuffer = lookupBuffer(emitter, relu.getInput());
      auto inputType = llvm::cast<RankedTensorType>(relu.getInput().getType());
      int64_t count = inputType.getNumElements();
      int64_t outBytes = byteSizeOf(relu.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("2 2 " + std::to_string(inputBuffer) + " " +
                          std::to_string(outputBuffer) + " 1 " +
                          std::to_string(count));
      emitter.bufferOf[relu.getResult()] = outputBuffer;
      continue;
    }
    // LAUNCH op_id 5 (SOFTMAX). Scalars are rows, width, log_softmax, in
    // that order -- see hal/emunpu_device.cpp's do_softmax. The kernel can
    // only ever normalize the last axis of a rank-2 buffer, so any other
    // axis the DSL asks for is a named error here, not a silent mismatch.
    // The DSL has no way to ask for log_softmax, so that scalar is always 0.
    if (auto softmax = llvm::dyn_cast<tldr::SoftmaxOp>(op)) {
      auto inputType = llvm::cast<RankedTensorType>(softmax.getInput().getType());
      int64_t lastAxis = inputType.getRank() - 1;
      int64_t axis = static_cast<int64_t>(softmax.getAxis());
      if (axis != lastAxis)
        die("the runtime's SOFTMAX kernel can only normalize the last axis "
            "(" +
            std::to_string(lastAxis) + "); got axis " + std::to_string(axis));
      int inputBuffer = lookupBuffer(emitter, softmax.getInput());
      int64_t rows = inputType.getDimSize(0);
      int64_t width = inputType.getDimSize(1);
      int64_t outBytes = byteSizeOf(softmax.getResult().getType());
      int outputBuffer = emitter.emitAlloc(outBytes);
      emitter.emitLaunch("5 2 " + std::to_string(inputBuffer) + " " +
                          std::to_string(outputBuffer) + " 3 " +
                          std::to_string(rows) + " " + std::to_string(width) +
                          " 0");
      emitter.bufferOf[softmax.getResult()] = outputBuffer;
      continue;
    }
    die("tldr-export does not lower op '" + op.getName().getStringRef().str() +
        "' yet (only linalg.matmul, arith.addf, arith.mulf, tldr.relu, "
        "tldr.softmax, tldr.rmsnorm, tldr.silu, tldr.gather, "
        "tldr.head_slice and tldr.mha_attention are wired up so far)");
  }
  returnOp = llvm::cast<func::ReturnOp>(entry.getTerminator());

  auto outputNamesAttr =
      funcOp->getAttrOfType<ArrayAttr>("tldr.output_names");
  if (!outputNamesAttr)
    die("function has no tldr.output_names attribute -- was this produced "
        "by tldr-import?");
  if (outputNamesAttr.size() != returnOp.getNumOperands())
    die("tldr.output_names has a different length than the return statement");

  for (unsigned i = 0; i < returnOp.getNumOperands(); ++i) {
    Value retVal = returnOp.getOperand(i);
    std::string name = llvm::cast<StringAttr>(outputNamesAttr[i]).str();
    int64_t bytes = byteSizeOf(retVal.getType());
    int bufferId = lookupBuffer(emitter, retVal);
    int slot = static_cast<int>(i);
    emitter.emitCopyD2H(slot, bufferId, bytes);
    headerOutputs.push_back({slot, bytes, name});
  }

  // Descending order, not ascending: a VIEW's id is always higher than its
  // base's (it can only be created after the base already has a buffer
  // id), so freeing high-to-low frees every view before the base it
  // names, which R17 requires. This also still frees every plain buffer
  // exactly once when no views exist at all.
  for (int id = emitter.nextBufferId - 1; id >= 0; --id)
    emitter.emitFree(id);

  llvm::outs() << ".version 1\n";
  for (const HeaderSlot &in : headerInputs)
    llvm::outs() << ".input  " << in.slot << " " << in.bytes << " " << in.name
                 << "\n";
  for (const HeaderSlot &out : headerOutputs)
    llvm::outs() << ".output " << out.slot << " " << out.bytes << " "
                 << out.name << "\n";
  llvm::outs() << "\n";

  int idx = 0;
  for (const std::string &line : emitter.instructions)
    llvm::outs() << line << "    // " << idx++ << "\n";
  llvm::outs() << "EOF    // " << idx << "\n";

  return 0;
}
