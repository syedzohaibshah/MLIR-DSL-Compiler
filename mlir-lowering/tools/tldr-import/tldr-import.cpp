// Imports the DSL frontend's JSON AST (Brief-1 DSL Frontend --json) into the
// tldr dialect. Deliberately narrow: it only understands the exact shapes
// Phase 2's minimal slice targets (a function body made of plain Assign
// statements whose right-hand side is a single BuiltinCall). Anything else
// is a clean, named error -- never a silent misinterpretation.
//
// Builtins wired up: relu, softmax, silu, rmsnorm, add, mul, matmul,
// embedding (-> tldr.gather) and mha_attention.

#include "tldr/TldrDialect.h"
#include "tldr/TldrOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Verifier.h"
#include "llvm/ADT/StringMap.h"
#include "llvm/Support/raw_ostream.h"

#include "json.hpp"

#include <fstream>
#include <set>
#include <string>
#include <vector>

using json = nlohmann::json;
using namespace mlir;

namespace {

[[noreturn]] void die(const llvm::Twine &message) {
  llvm::errs() << "tldr-import: error: " << message << "\n";
  std::exit(1);
}

Type dtypeToElementType(const std::string &dtype, MLIRContext *ctx) {
  if (dtype == "f32")
    return Float32Type::get(ctx);
  if (dtype == "f64")
    return Float64Type::get(ctx);
  if (dtype == "i32")
    return IntegerType::get(ctx, 32);
  die("unsupported dtype '" + dtype + "'");
}

// A DSL parameter is either a tensor (has "shape") or a scalar (does not).
Type paramType(const json &param, MLIRContext *ctx) {
  Type elemType = dtypeToElementType(param.at("dtype").get<std::string>(), ctx);
  if (!param.contains("shape"))
    return elemType;

  llvm::SmallVector<int64_t> shape;
  for (const json &dim : param.at("shape")) {
    if (!dim.is_number_integer())
      die("symbolic shape dimensions are not supported by the importer yet "
          "(param '" +
          param.at("name").get<std::string>() + "')");
    shape.push_back(dim.get<int64_t>());
  }
  return RankedTensorType::get(shape, elemType);
}

Value lookupVariable(const json &node, const llvm::StringMap<Value> &symtab) {
  if (node.at("kind").get<std::string>() != "Variable")
    die("the importer only supports a plain variable as a builtin-call "
        "argument right now, got AST kind '" +
        node.at("kind").get<std::string>() + "'");
  std::string name = node.at("name").get<std::string>();
  auto it = symtab.find(name);
  if (it == symtab.end())
    die("variable '" + name + "' is used before it is assigned");
  return it->second;
}

// The importer only supports a literal constant for a builtin's scalar
// arguments right now -- `what` names the argument in the error message.
double requireConstant(const json &node, const std::string &what) {
  if (node.at("kind").get<std::string>() != "Constant")
    die(what + " must be a literal constant right now, got AST kind '" +
        node.at("kind").get<std::string>() + "'");
  return node.at("value").get<double>();
}

int64_t requireConstantInt(const json &node, const std::string &what) {
  double value = requireConstant(node, what);
  if (value != static_cast<int64_t>(value))
    die(what + " must be a whole number, got " + std::to_string(value));
  return static_cast<int64_t>(value);
}

Value lowerBuiltinCall(OpBuilder &builder, Location loc, const json &call,
                        const llvm::StringMap<Value> &symtab) {
  std::string op = call.at("op").get<std::string>();
  const json &args = call.at("args");

  if (op == "relu") {
    if (args.size() != 1)
      die("relu expects exactly 1 argument, got " +
          std::to_string(args.size()));
    Value input = lookupVariable(args[0], symtab);
    return builder.create<tldr::ReluOp>(loc, input.getType(), input);
  }

  if (op == "softmax") {
    if (args.size() != 2)
      die("softmax expects exactly 2 arguments, got " +
          std::to_string(args.size()));
    Value input = lookupVariable(args[0], symtab);
    int64_t axis = requireConstantInt(args[1], "softmax's axis argument");
    return builder.create<tldr::SoftmaxOp>(loc, input.getType(), input, axis);
  }

  if (op == "silu") {
    if (args.size() != 1)
      die("silu expects exactly 1 argument, got " +
          std::to_string(args.size()));
    Value input = lookupVariable(args[0], symtab);
    return builder.create<tldr::SiluOp>(loc, input.getType(), input);
  }

  if (op == "rmsnorm") {
    if (args.size() != 3)
      die("rmsnorm expects exactly 3 arguments, got " +
          std::to_string(args.size()));
    Value input = lookupVariable(args[0], symtab);
    Value gamma = lookupVariable(args[1], symtab);
    double eps = requireConstant(args[2], "rmsnorm's epsilon argument");
    return builder.create<tldr::RmsNormOp>(
        loc, input.getType(), input, gamma,
        builder.getF32FloatAttr(static_cast<float>(eps)));
  }

  if (op == "add" || op == "mul") {
    if (args.size() != 2)
      die(op + " expects exactly 2 arguments, got " +
          std::to_string(args.size()));
    Value a = lookupVariable(args[0], symtab);
    Value b = lookupVariable(args[1], symtab);
    if (a.getType() != b.getType())
      die(op + "'s operands must have the same type");
    if (op == "add")
      return builder.create<arith::AddFOp>(loc, a, b);
    return builder.create<arith::MulFOp>(loc, a, b);
  }

  if (op == "matmul") {
    if (args.size() != 2)
      die("matmul expects exactly 2 arguments, got " +
          std::to_string(args.size()));
    Value a = lookupVariable(args[0], symtab);
    Value b = lookupVariable(args[1], symtab);
    auto aType = llvm::cast<RankedTensorType>(a.getType());
    auto bType = llvm::cast<RankedTensorType>(b.getType());
    if (aType.getRank() != 2 || bType.getRank() != 2)
      die("matmul only supports rank-2 tensors");
    if (aType.getDimSize(1) != bType.getDimSize(0))
      die("matmul operand shapes don't share a K dimension: " +
          std::to_string(aType.getDimSize(1)) + " vs " +
          std::to_string(bType.getDimSize(0)));
    auto resultType = RankedTensorType::get(
        {aType.getDimSize(0), bType.getDimSize(1)}, aType.getElementType());
    Value init = builder.create<tensor::EmptyOp>(
        loc, resultType.getShape(), resultType.getElementType());
    return builder
        .create<linalg::MatmulOp>(loc, TypeRange{resultType},
                                   ValueRange{a, b}, ValueRange{init})
        .getResult(0);
  }

  if (op == "embedding") {
    if (args.size() != 2)
      die("embedding expects exactly 2 arguments, got " +
          std::to_string(args.size()));
    // The DSL's order is (ids, weights); tldr.gather's is (table, indices)
    // -- the opposite -- matching GATHER_OP's own buffer order, not the
    // DSL's.
    Value ids = lookupVariable(args[0], symtab);
    Value weights = lookupVariable(args[1], symtab);
    auto idsType = llvm::cast<RankedTensorType>(ids.getType());
    auto weightsType = llvm::cast<RankedTensorType>(weights.getType());
    if (idsType.getRank() != 1)
      die("embedding's ids argument must be a rank-1 tensor");
    if (weightsType.getRank() != 2)
      die("embedding's weights argument must be a rank-2 tensor");
    auto resultType = RankedTensorType::get(
        {idsType.getDimSize(0), weightsType.getDimSize(1)},
        weightsType.getElementType());
    return builder.create<tldr::GatherOp>(loc, resultType, weights, ids);
  }

  if (op == "mha_attention") {
    if (args.size() != 5)
      die("mha_attention expects exactly 5 arguments, got " +
          std::to_string(args.size()));
    Value q = lookupVariable(args[0], symtab);
    Value k = lookupVariable(args[1], symtab);
    Value v = lookupVariable(args[2], symtab);
    int64_t numHeads =
        requireConstantInt(args[3], "mha_attention's num_heads argument");
    int64_t causal =
        requireConstantInt(args[4], "mha_attention's causal argument");
    if (causal != 0 && causal != 1)
      die("mha_attention's causal argument must be 0 or 1, got " +
          std::to_string(causal));
    return builder.create<tldr::MhaAttentionOp>(
        loc, q.getType(), q, k, v, numHeads, static_cast<bool>(causal));
  }

  die("the importer does not lower builtin op '" + op +
      "' yet (only relu/softmax/silu/rmsnorm/add/mul/matmul/embedding/"
      "mha_attention are wired up so far)");
}

} // namespace

int main(int argc, char **argv) {
  if (argc != 2) {
    llvm::errs() << "usage: tldr-import <ast.json>\n";
    return 1;
  }

  std::ifstream in(argv[1]);
  if (!in)
    die(std::string("could not open '") + argv[1] + "'");

  json root;
  try {
    in >> root;
  } catch (const json::parse_error &e) {
    die(std::string("failed to parse JSON: ") + e.what());
  }

  MLIRContext context;
  context.getOrLoadDialect<tldr::TldrDialect>();
  context.getOrLoadDialect<func::FuncDialect>();
  context.getOrLoadDialect<linalg::LinalgDialect>();
  context.getOrLoadDialect<tensor::TensorDialect>();
  context.getOrLoadDialect<arith::ArithDialect>();

  OpBuilder builder(&context);
  Location loc = builder.getUnknownLoc();
  auto module = ModuleOp::create(loc);
  builder.setInsertionPointToEnd(module.getBody());

  std::string funcname = root.at("funcname").get<std::string>();
  const json &params = root.at("params");
  const json &returnsJson = root.at("returns");

  std::vector<Type> argTypes;
  std::vector<std::string> argNames;
  for (const json &p : params) {
    argTypes.push_back(paramType(p, &context));
    argNames.push_back(p.at("name").get<std::string>());
  }

  std::vector<std::string> outputOrder;
  for (const json &r : returnsJson)
    outputOrder.push_back(r.get<std::string>());
  std::set<std::string> outputSet(outputOrder.begin(), outputOrder.end());

  std::vector<Type> resultTypes;
  for (const std::string &name : outputOrder) {
    auto it = std::find(argNames.begin(), argNames.end(), name);
    if (it == argNames.end())
      die("return name '" + name +
          "' is not a parameter -- the importer only supports a return name "
          "that is also an input/output parameter right now");
    resultTypes.push_back(argTypes[std::distance(argNames.begin(), it)]);
  }

  auto funcType = builder.getFunctionType(argTypes, resultTypes);
  auto funcOp = builder.create<func::FuncOp>(loc, funcname, funcType);
  Block *entry = funcOp.addEntryBlock();

  // MLIR's own printed form only keeps %arg0, %arg1, ... -- the DSL's real
  // parameter names ("A", "B", ...) would otherwise be lost here forever.
  // The bytecode-contract header needs those names, so they're carried as
  // explicit attributes rather than relied on implicitly.
  llvm::StringMap<Value> symtab;
  for (size_t i = 0; i < argNames.size(); ++i) {
    symtab[argNames[i]] = entry->getArgument(i);
    funcOp.setArgAttr(i, "tldr.name", builder.getStringAttr(argNames[i]));
    if (outputSet.count(argNames[i]))
      funcOp.setArgAttr(i, "tldr.output", builder.getUnitAttr());
  }
  // Likewise, "which function result is named what" only exists in the
  // JSON's "returns" list right now; outputOrder is that list, in exactly
  // the order the function's result types (and so `return`'s operands)
  // were built from above, so it can be attached as-is.
  llvm::SmallVector<llvm::StringRef> outputOrderRefs(outputOrder.begin(),
                                                      outputOrder.end());
  funcOp->setAttr("tldr.output_names",
                   builder.getStrArrayAttr(outputOrderRefs));

  builder.setInsertionPointToStart(entry);

  for (const json &stmt : root.at("body")) {
    std::string kind = stmt.at("kind").get<std::string>();
    if (kind != "Assign")
      die("the importer only supports Assign statements right now, got AST "
          "kind '" +
          kind + "'");

    const json &target = stmt.at("target");
    if (target.at("kind").get<std::string>() != "Variable")
      die("the importer only supports assigning to a plain variable right "
          "now, not a subscript target");
    std::string targetName = target.at("name").get<std::string>();

    const json &value = stmt.at("value");
    if (value.at("kind").get<std::string>() != "BuiltinCall")
      die("the importer only supports a builtin-call right-hand side right "
          "now, got AST kind '" +
          value.at("kind").get<std::string>() + "'");

    symtab[targetName] = lowerBuiltinCall(builder, loc, value, symtab);
  }

  llvm::SmallVector<Value> retVals;
  for (const std::string &name : outputOrder) {
    auto it = symtab.find(name);
    if (it == symtab.end())
      die("output '" + name + "' was never assigned in the function body");
    retVals.push_back(it->second);
  }
  builder.create<func::ReturnOp>(loc, retVals);

  if (failed(verify(module))) {
    module.print(llvm::errs());
    return 1;
  }

  module.print(llvm::outs());
  llvm::outs() << "\n";
  return 0;
}
