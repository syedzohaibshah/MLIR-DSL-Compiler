# Running mini-llama: the complete test

The commands, then the complete content at every stage of the pipeline for
`mini_llama.tldr` -- the downsized 2-layer Llama-3 forward pass. Nothing
else is covered here; see `MIDDLE_END_TESTING.md` for the individual-op
tests and `MINI_LLAMA_ARCHITECTURE.html` for the architecture diagrams.

## Commands

```bash
./tldr_compiler mlir-lowering/test/fixtures/mini_llama.tldr --json
./tldr-import mlir-lowering/test/fixtures/mini_llama.json | ./tldr-export /dev/stdin > mini_llama.bc.txt
./run_program mini_llama.bc.txt
```

## Stage 1: the DSL source (`mini_llama.tldr`)

```
mini_llama(
    X : Tensor[f32, (3, 8)],
    L0_Wq0 : Tensor[f32, (8, 4)],
    L0_Wk0 : Tensor[f32, (8, 4)],
    L0_Wv0 : Tensor[f32, (8, 4)],
    L0_Wq1 : Tensor[f32, (8, 4)],
    L0_Wk1 : Tensor[f32, (8, 4)],
    L0_Wv1 : Tensor[f32, (8, 4)],
    L0_Wo0 : Tensor[f32, (4, 8)],
    L0_Wo1 : Tensor[f32, (4, 8)],
    L0_AttnNorm : Tensor[f32, (8,)],
    L0_FfnNorm : Tensor[f32, (8,)],
    L0_W1 : Tensor[f32, (8, 16)],
    L0_W3 : Tensor[f32, (8, 16)],
    L0_W2 : Tensor[f32, (16, 8)],
    L1_Wq0 : Tensor[f32, (8, 4)],
    L1_Wk0 : Tensor[f32, (8, 4)],
    L1_Wv0 : Tensor[f32, (8, 4)],
    L1_Wq1 : Tensor[f32, (8, 4)],
    L1_Wk1 : Tensor[f32, (8, 4)],
    L1_Wv1 : Tensor[f32, (8, 4)],
    L1_Wo0 : Tensor[f32, (4, 8)],
    L1_Wo1 : Tensor[f32, (4, 8)],
    L1_AttnNorm : Tensor[f32, (8,)],
    L1_FfnNorm : Tensor[f32, (8,)],
    L1_W1 : Tensor[f32, (8, 16)],
    L1_W3 : Tensor[f32, (8, 16)],
    L1_W2 : Tensor[f32, (16, 8)],
    FinalNorm : Tensor[f32, (8,)],
    OutputProj : Tensor[f32, (8, 16)],
    Logits : Tensor[f32, (3, 16)]
) -> [Logits] {
    L0_Xn = rmsnorm(X, L0_AttnNorm, 0.00001)
    L0_Q0 = matmul(L0_Xn, L0_Wq0)
    L0_K0 = matmul(L0_Xn, L0_Wk0)
    L0_V0 = matmul(L0_Xn, L0_Wv0)
    L0_Q1 = matmul(L0_Xn, L0_Wq1)
    L0_K1 = matmul(L0_Xn, L0_Wk1)
    L0_V1 = matmul(L0_Xn, L0_Wv1)
    L0_H0 = mha_attention(L0_Q0, L0_K0, L0_V0, 1, 1)
    L0_H1 = mha_attention(L0_Q1, L0_K1, L0_V1, 1, 1)
    L0_O0 = matmul(L0_H0, L0_Wo0)
    L0_O1 = matmul(L0_H1, L0_Wo1)
    L0_AttnOut = add(L0_O0, L0_O1)
    L0_Resid1 = add(X, L0_AttnOut)
    L0_Xn2 = rmsnorm(L0_Resid1, L0_FfnNorm, 0.00001)
    L0_Gate = matmul(L0_Xn2, L0_W1)
    L0_Up = matmul(L0_Xn2, L0_W3)
    L0_GateAct = silu(L0_Gate)
    L0_FfnMid = mul(L0_GateAct, L0_Up)
    L0_FfnOut = matmul(L0_FfnMid, L0_W2)
    L0_Out = add(L0_Resid1, L0_FfnOut)

    L1_Xn = rmsnorm(L0_Out, L1_AttnNorm, 0.00001)
    L1_Q0 = matmul(L1_Xn, L1_Wq0)
    L1_K0 = matmul(L1_Xn, L1_Wk0)
    L1_V0 = matmul(L1_Xn, L1_Wv0)
    L1_Q1 = matmul(L1_Xn, L1_Wq1)
    L1_K1 = matmul(L1_Xn, L1_Wk1)
    L1_V1 = matmul(L1_Xn, L1_Wv1)
    L1_H0 = mha_attention(L1_Q0, L1_K0, L1_V0, 1, 1)
    L1_H1 = mha_attention(L1_Q1, L1_K1, L1_V1, 1, 1)
    L1_O0 = matmul(L1_H0, L1_Wo0)
    L1_O1 = matmul(L1_H1, L1_Wo1)
    L1_AttnOut = add(L1_O0, L1_O1)
    L1_Resid1 = add(L0_Out, L1_AttnOut)
    L1_Xn2 = rmsnorm(L1_Resid1, L1_FfnNorm, 0.00001)
    L1_Gate = matmul(L1_Xn2, L1_W1)
    L1_Up = matmul(L1_Xn2, L1_W3)
    L1_GateAct = silu(L1_Gate)
    L1_FfnMid = mul(L1_GateAct, L1_Up)
    L1_FfnOut = matmul(L1_FfnMid, L1_W2)
    L1_Out = add(L1_Resid1, L1_FfnOut)

    FinalXn = rmsnorm(L1_Out, FinalNorm, 0.00001)
    Logits = matmul(FinalXn, OutputProj)
}
```

## Stage 2: the JSON AST (`mini_llama.json`)

Not reproduced here -- it's the same 42 statements and 30 parameters above,
one JSON object per AST node, 1771 lines. See the file itself at
`mlir-lowering/test/fixtures/mini_llama.json`.

## Stage 3: tldr-dialect MLIR (`tldr-import`'s output)

```mlir
module {
  func.func @mini_llama(%arg0: tensor<3x8xf32> {tldr.name = "X"}, %arg1: tensor<8x4xf32> {tldr.name = "L0_Wq0"}, %arg2: tensor<8x4xf32> {tldr.name = "L0_Wk0"}, %arg3: tensor<8x4xf32> {tldr.name = "L0_Wv0"}, %arg4: tensor<8x4xf32> {tldr.name = "L0_Wq1"}, %arg5: tensor<8x4xf32> {tldr.name = "L0_Wk1"}, %arg6: tensor<8x4xf32> {tldr.name = "L0_Wv1"}, %arg7: tensor<4x8xf32> {tldr.name = "L0_Wo0"}, %arg8: tensor<4x8xf32> {tldr.name = "L0_Wo1"}, %arg9: tensor<8xf32> {tldr.name = "L0_AttnNorm"}, %arg10: tensor<8xf32> {tldr.name = "L0_FfnNorm"}, %arg11: tensor<8x16xf32> {tldr.name = "L0_W1"}, %arg12: tensor<8x16xf32> {tldr.name = "L0_W3"}, %arg13: tensor<16x8xf32> {tldr.name = "L0_W2"}, %arg14: tensor<8x4xf32> {tldr.name = "L1_Wq0"}, %arg15: tensor<8x4xf32> {tldr.name = "L1_Wk0"}, %arg16: tensor<8x4xf32> {tldr.name = "L1_Wv0"}, %arg17: tensor<8x4xf32> {tldr.name = "L1_Wq1"}, %arg18: tensor<8x4xf32> {tldr.name = "L1_Wk1"}, %arg19: tensor<8x4xf32> {tldr.name = "L1_Wv1"}, %arg20: tensor<4x8xf32> {tldr.name = "L1_Wo0"}, %arg21: tensor<4x8xf32> {tldr.name = "L1_Wo1"}, %arg22: tensor<8xf32> {tldr.name = "L1_AttnNorm"}, %arg23: tensor<8xf32> {tldr.name = "L1_FfnNorm"}, %arg24: tensor<8x16xf32> {tldr.name = "L1_W1"}, %arg25: tensor<8x16xf32> {tldr.name = "L1_W3"}, %arg26: tensor<16x8xf32> {tldr.name = "L1_W2"}, %arg27: tensor<8xf32> {tldr.name = "FinalNorm"}, %arg28: tensor<8x16xf32> {tldr.name = "OutputProj"}, %arg29: tensor<3x16xf32> {tldr.name = "Logits", tldr.output}) -> tensor<3x16xf32> attributes {tldr.output_names = ["Logits"]} {
    %0 = tldr.rmsnorm %arg0, %arg9 {eps = 9.99999974E-6 : f32} : tensor<3x8xf32>, tensor<8xf32>
    %1 = tensor.empty() : tensor<3x4xf32>
    %2 = linalg.matmul ins(%0, %arg1 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%1 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %3 = tensor.empty() : tensor<3x4xf32>
    %4 = linalg.matmul ins(%0, %arg2 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%3 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %5 = tensor.empty() : tensor<3x4xf32>
    %6 = linalg.matmul ins(%0, %arg3 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%5 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %7 = tensor.empty() : tensor<3x4xf32>
    %8 = linalg.matmul ins(%0, %arg4 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%7 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %9 = tensor.empty() : tensor<3x4xf32>
    %10 = linalg.matmul ins(%0, %arg5 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%9 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %11 = tensor.empty() : tensor<3x4xf32>
    %12 = linalg.matmul ins(%0, %arg6 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%11 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %13 = tldr.mha_attention %2, %4, %6 {causal = true, num_heads = 1 : i64} : tensor<3x4xf32>
    %14 = tldr.mha_attention %8, %10, %12 {causal = true, num_heads = 1 : i64} : tensor<3x4xf32>
    %15 = tensor.empty() : tensor<3x8xf32>
    %16 = linalg.matmul ins(%13, %arg7 : tensor<3x4xf32>, tensor<4x8xf32>) outs(%15 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %17 = tensor.empty() : tensor<3x8xf32>
    %18 = linalg.matmul ins(%14, %arg8 : tensor<3x4xf32>, tensor<4x8xf32>) outs(%17 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %19 = arith.addf %16, %18 : tensor<3x8xf32>
    %20 = arith.addf %arg0, %19 : tensor<3x8xf32>
    %21 = tldr.rmsnorm %20, %arg10 {eps = 9.99999974E-6 : f32} : tensor<3x8xf32>, tensor<8xf32>
    %22 = tensor.empty() : tensor<3x16xf32>
    %23 = linalg.matmul ins(%21, %arg11 : tensor<3x8xf32>, tensor<8x16xf32>) outs(%22 : tensor<3x16xf32>) -> tensor<3x16xf32>
    %24 = tensor.empty() : tensor<3x16xf32>
    %25 = linalg.matmul ins(%21, %arg12 : tensor<3x8xf32>, tensor<8x16xf32>) outs(%24 : tensor<3x16xf32>) -> tensor<3x16xf32>
    %26 = tldr.silu %23 : tensor<3x16xf32>
    %27 = arith.mulf %26, %25 : tensor<3x16xf32>
    %28 = tensor.empty() : tensor<3x8xf32>
    %29 = linalg.matmul ins(%27, %arg13 : tensor<3x16xf32>, tensor<16x8xf32>) outs(%28 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %30 = arith.addf %20, %29 : tensor<3x8xf32>
    %31 = tldr.rmsnorm %30, %arg22 {eps = 9.99999974E-6 : f32} : tensor<3x8xf32>, tensor<8xf32>
    %32 = tensor.empty() : tensor<3x4xf32>
    %33 = linalg.matmul ins(%31, %arg14 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%32 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %34 = tensor.empty() : tensor<3x4xf32>
    %35 = linalg.matmul ins(%31, %arg15 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%34 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %36 = tensor.empty() : tensor<3x4xf32>
    %37 = linalg.matmul ins(%31, %arg16 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%36 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %38 = tensor.empty() : tensor<3x4xf32>
    %39 = linalg.matmul ins(%31, %arg17 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%38 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %40 = tensor.empty() : tensor<3x4xf32>
    %41 = linalg.matmul ins(%31, %arg18 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%40 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %42 = tensor.empty() : tensor<3x4xf32>
    %43 = linalg.matmul ins(%31, %arg19 : tensor<3x8xf32>, tensor<8x4xf32>) outs(%42 : tensor<3x4xf32>) -> tensor<3x4xf32>
    %44 = tldr.mha_attention %33, %35, %37 {causal = true, num_heads = 1 : i64} : tensor<3x4xf32>
    %45 = tldr.mha_attention %39, %41, %43 {causal = true, num_heads = 1 : i64} : tensor<3x4xf32>
    %46 = tensor.empty() : tensor<3x8xf32>
    %47 = linalg.matmul ins(%44, %arg20 : tensor<3x4xf32>, tensor<4x8xf32>) outs(%46 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %48 = tensor.empty() : tensor<3x8xf32>
    %49 = linalg.matmul ins(%45, %arg21 : tensor<3x4xf32>, tensor<4x8xf32>) outs(%48 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %50 = arith.addf %47, %49 : tensor<3x8xf32>
    %51 = arith.addf %30, %50 : tensor<3x8xf32>
    %52 = tldr.rmsnorm %51, %arg23 {eps = 9.99999974E-6 : f32} : tensor<3x8xf32>, tensor<8xf32>
    %53 = tensor.empty() : tensor<3x16xf32>
    %54 = linalg.matmul ins(%52, %arg24 : tensor<3x8xf32>, tensor<8x16xf32>) outs(%53 : tensor<3x16xf32>) -> tensor<3x16xf32>
    %55 = tensor.empty() : tensor<3x16xf32>
    %56 = linalg.matmul ins(%52, %arg25 : tensor<3x8xf32>, tensor<8x16xf32>) outs(%55 : tensor<3x16xf32>) -> tensor<3x16xf32>
    %57 = tldr.silu %54 : tensor<3x16xf32>
    %58 = arith.mulf %57, %56 : tensor<3x16xf32>
    %59 = tensor.empty() : tensor<3x8xf32>
    %60 = linalg.matmul ins(%58, %arg26 : tensor<3x16xf32>, tensor<16x8xf32>) outs(%59 : tensor<3x8xf32>) -> tensor<3x8xf32>
    %61 = arith.addf %51, %60 : tensor<3x8xf32>
    %62 = tldr.rmsnorm %61, %arg27 {eps = 9.99999974E-6 : f32} : tensor<3x8xf32>, tensor<8xf32>
    %63 = tensor.empty() : tensor<3x16xf32>
    %64 = linalg.matmul ins(%62, %arg28 : tensor<3x8xf32>, tensor<8x16xf32>) outs(%63 : tensor<3x16xf32>) -> tensor<3x16xf32>
    return %64 : tensor<3x16xf32>
  }
}
```

## Stage 4: bytecode (`tldr-export`'s output, `mini_llama.bc.txt`)

```
.version 1
.input  0 96 X
.input  1 128 L0_Wq0
.input  2 128 L0_Wk0
.input  3 128 L0_Wv0
.input  4 128 L0_Wq1
.input  5 128 L0_Wk1
.input  6 128 L0_Wv1
.input  7 128 L0_Wo0
.input  8 128 L0_Wo1
.input  9 32 L0_AttnNorm
.input  10 32 L0_FfnNorm
.input  11 512 L0_W1
.input  12 512 L0_W3
.input  13 512 L0_W2
.input  14 128 L1_Wq0
.input  15 128 L1_Wk0
.input  16 128 L1_Wv0
.input  17 128 L1_Wq1
.input  18 128 L1_Wk1
.input  19 128 L1_Wv1
.input  20 128 L1_Wo0
.input  21 128 L1_Wo1
.input  22 32 L1_AttnNorm
.input  23 32 L1_FfnNorm
.input  24 512 L1_W1
.input  25 512 L1_W3
.input  26 512 L1_W2
.input  27 32 FinalNorm
.input  28 512 OutputProj
.input  29 4 attn0_scale
.input  30 36 attn0_mask
.input  31 4 attn1_scale
.input  32 36 attn1_mask
.input  33 4 attn2_scale
.input  34 36 attn2_mask
.input  35 4 attn3_scale
.input  36 36 attn3_mask
.output 0 192 Logits

ALLOC 96    // 0
COPY_H2D 0 0 96    // 1
ALLOC 128    // 2
COPY_H2D 1 1 128    // 3
ALLOC 128    // 4
COPY_H2D 2 2 128    // 5
ALLOC 128    // 6
COPY_H2D 3 3 128    // 7
ALLOC 128    // 8
COPY_H2D 4 4 128    // 9
ALLOC 128    // 10
COPY_H2D 5 5 128    // 11
ALLOC 128    // 12
COPY_H2D 6 6 128    // 13
ALLOC 128    // 14
COPY_H2D 7 7 128    // 15
ALLOC 128    // 16
COPY_H2D 8 8 128    // 17
ALLOC 32    // 18
COPY_H2D 9 9 32    // 19
ALLOC 32    // 20
COPY_H2D 10 10 32    // 21
ALLOC 512    // 22
COPY_H2D 11 11 512    // 23
ALLOC 512    // 24
COPY_H2D 12 12 512    // 25
ALLOC 512    // 26
COPY_H2D 13 13 512    // 27
ALLOC 128    // 28
COPY_H2D 14 14 128    // 29
ALLOC 128    // 30
COPY_H2D 15 15 128    // 31
ALLOC 128    // 32
COPY_H2D 16 16 128    // 33
ALLOC 128    // 34
COPY_H2D 17 17 128    // 35
ALLOC 128    // 36
COPY_H2D 18 18 128    // 37
ALLOC 128    // 38
COPY_H2D 19 19 128    // 39
ALLOC 128    // 40
COPY_H2D 20 20 128    // 41
ALLOC 128    // 42
COPY_H2D 21 21 128    // 43
ALLOC 32    // 44
COPY_H2D 22 22 32    // 45
ALLOC 32    // 46
COPY_H2D 23 23 32    // 47
ALLOC 512    // 48
COPY_H2D 24 24 512    // 49
ALLOC 512    // 50
COPY_H2D 25 25 512    // 51
ALLOC 512    // 52
COPY_H2D 26 26 512    // 53
ALLOC 32    // 54
COPY_H2D 27 27 32    // 55
ALLOC 512    // 56
COPY_H2D 28 28 512    // 57
ALLOC 96    // 58
LAUNCH 4 3 0 9 29 3 3 8 925353388    // 59
ALLOC 48    // 60
LAUNCH 0 3 29 1 30 3 3 4 8    // 61
ALLOC 48    // 62
LAUNCH 0 3 29 2 31 3 3 4 8    // 63
ALLOC 48    // 64
LAUNCH 0 3 29 3 32 3 3 4 8    // 65
ALLOC 48    // 66
LAUNCH 0 3 29 4 33 3 3 4 8    // 67
ALLOC 48    // 68
LAUNCH 0 3 29 5 34 3 3 4 8    // 69
ALLOC 48    // 70
LAUNCH 0 3 29 6 35 3 3 4 8    // 71
ALLOC 36    // 72
LAUNCH 12 3 30 31 36 5 3 4 3 1 0    // 73
ALLOC 4    // 74
COPY_H2D 37 29 4    // 75
ALLOC 36    // 76
LAUNCH 8 3 36 37 38 3 9 2 1    // 77
ALLOC 36    // 78
COPY_H2D 39 30 36    // 79
ALLOC 36    // 80
LAUNCH 1 3 38 39 40 1 9    // 81
ALLOC 36    // 82
LAUNCH 5 2 40 41 3 3 3 0    // 83
ALLOC 48    // 84
LAUNCH 0 3 41 32 42 3 3 4 3    // 85
ALLOC 36    // 86
LAUNCH 12 3 33 34 43 5 3 4 3 1 0    // 87
ALLOC 4    // 88
COPY_H2D 44 31 4    // 89
ALLOC 36    // 90
LAUNCH 8 3 43 44 45 3 9 2 1    // 91
ALLOC 36    // 92
COPY_H2D 46 32 36    // 93
ALLOC 36    // 94
LAUNCH 1 3 45 46 47 1 9    // 95
ALLOC 36    // 96
LAUNCH 5 2 47 48 3 3 3 0    // 97
ALLOC 48    // 98
LAUNCH 0 3 48 35 49 3 3 4 3    // 99
ALLOC 96    // 100
LAUNCH 0 3 42 7 50 3 3 8 4    // 101
ALLOC 96    // 102
LAUNCH 0 3 49 8 51 3 3 8 4    // 103
ALLOC 96    // 104
LAUNCH 1 3 50 51 52 1 24    // 105
ALLOC 96    // 106
LAUNCH 1 3 0 52 53 1 24    // 107
ALLOC 96    // 108
LAUNCH 4 3 53 10 54 3 3 8 925353388    // 109
ALLOC 192    // 110
LAUNCH 0 3 54 11 55 3 3 16 8    // 111
ALLOC 192    // 112
LAUNCH 0 3 54 12 56 3 3 16 8    // 113
ALLOC 192    // 114
LAUNCH 7 2 55 57 4 48 8 0 0    // 115
ALLOC 192    // 116
LAUNCH 8 3 57 56 58 3 48 2 0    // 117
ALLOC 96    // 118
LAUNCH 0 3 58 13 59 3 3 8 16    // 119
ALLOC 96    // 120
LAUNCH 1 3 53 59 60 1 24    // 121
ALLOC 96    // 122
LAUNCH 4 3 60 22 61 3 3 8 925353388    // 123
ALLOC 48    // 124
LAUNCH 0 3 61 14 62 3 3 4 8    // 125
ALLOC 48    // 126
LAUNCH 0 3 61 15 63 3 3 4 8    // 127
ALLOC 48    // 128
LAUNCH 0 3 61 16 64 3 3 4 8    // 129
ALLOC 48    // 130
LAUNCH 0 3 61 17 65 3 3 4 8    // 131
ALLOC 48    // 132
LAUNCH 0 3 61 18 66 3 3 4 8    // 133
ALLOC 48    // 134
LAUNCH 0 3 61 19 67 3 3 4 8    // 135
ALLOC 36    // 136
LAUNCH 12 3 62 63 68 5 3 4 3 1 0    // 137
ALLOC 4    // 138
COPY_H2D 69 33 4    // 139
ALLOC 36    // 140
LAUNCH 8 3 68 69 70 3 9 2 1    // 141
ALLOC 36    // 142
COPY_H2D 71 34 36    // 143
ALLOC 36    // 144
LAUNCH 1 3 70 71 72 1 9    // 145
ALLOC 36    // 146
LAUNCH 5 2 72 73 3 3 3 0    // 147
ALLOC 48    // 148
LAUNCH 0 3 73 64 74 3 3 4 3    // 149
ALLOC 36    // 150
LAUNCH 12 3 65 66 75 5 3 4 3 1 0    // 151
ALLOC 4    // 152
COPY_H2D 76 35 4    // 153
ALLOC 36    // 154
LAUNCH 8 3 75 76 77 3 9 2 1    // 155
ALLOC 36    // 156
COPY_H2D 78 36 36    // 157
ALLOC 36    // 158
LAUNCH 1 3 77 78 79 1 9    // 159
ALLOC 36    // 160
LAUNCH 5 2 79 80 3 3 3 0    // 161
ALLOC 48    // 162
LAUNCH 0 3 80 67 81 3 3 4 3    // 163
ALLOC 96    // 164
LAUNCH 0 3 74 20 82 3 3 8 4    // 165
ALLOC 96    // 166
LAUNCH 0 3 81 21 83 3 3 8 4    // 167
ALLOC 96    // 168
LAUNCH 1 3 82 83 84 1 24    // 169
ALLOC 96    // 170
LAUNCH 1 3 60 84 85 1 24    // 171
ALLOC 96    // 172
LAUNCH 4 3 85 23 86 3 3 8 925353388    // 173
ALLOC 192    // 174
LAUNCH 0 3 86 24 87 3 3 16 8    // 175
ALLOC 192    // 176
LAUNCH 0 3 86 25 88 3 3 16 8    // 177
ALLOC 192    // 178
LAUNCH 7 2 87 89 4 48 8 0 0    // 179
ALLOC 192    // 180
LAUNCH 8 3 89 88 90 3 48 2 0    // 181
ALLOC 96    // 182
LAUNCH 0 3 90 26 91 3 3 8 16    // 183
ALLOC 96    // 184
LAUNCH 1 3 85 91 92 1 24    // 185
ALLOC 96    // 186
LAUNCH 4 3 92 27 93 3 3 8 925353388    // 187
ALLOC 192    // 188
LAUNCH 0 3 93 28 94 3 3 16 8    // 189
COPY_D2H 0 94 192    // 190
FREE 0    // 191
... FREE 1 through FREE 94 ...
EOF    // 286
```

## Stage 5: the output (`run_program`'s result)

```
output slot 0 (Logits): 614.938 615.376 615.813 616.25 616.687 617.125 617.562 617.999 618.437 618.874 619.311 619.749 620.186 620.623 621.06 621.498 613.924 614.404 614.883 615.363 615.842 616.321 616.801 617.28 617.76 618.239 618.718 619.198 619.677 620.157 620.636 621.115 -740.048 -733.342 -726.635 -719.929 -713.223 -706.517 -699.811 -693.104 -686.398 -679.692 -672.986 -666.28 -659.573 -652.867 -646.161 -639.455
```

3 rows of 16 (token x vocab logit). Deterministic -- running it again
reproduces this exactly, because `run_program`'s synthetic test data
(`value[i] = i - N/2`) never changes.
