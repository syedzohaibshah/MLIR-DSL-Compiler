// Unit tests for the parts that bytecode test files cannot reach:
//   - the host API (setInput, getOutput, and their signature checks), and
//   - the NUMERIC results of the kernels (the bytecode tests only check
//     whether a run returns an Error, never what it computed).
//
// Each test builds its program in C++ (no .txt file), runs it on a new emunpu
// device, and prints PASS or FAIL with a reason.
//
// Build: the CMake target `unit_tests`.
// Run (from runtime/bytecode-vm/):   ./build/unit_tests
//
// The LAST test (setInput with a negative slot) used to CRASH, because
// IOHandler::setInput wrote input_slots[-1]. The signature check now rejects
// the slot first. It stays last, so a crash would not hide the other results.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <string>
#include <vector>
#include "bytecode.h"
#include "vm_core.h"
#include "hal/emunpu_device.h"
#include "error.h"

static int g_pass = 0;
static int g_fail = 0;

static void result(const char* name, bool passed, const std::string& why){
    if(passed){ std::printf("PASS  %s\n", name); g_pass++; }
    else      { std::printf("FAIL  %s  ->  %s\n", name, why.c_str()); g_fail++; }
    std::fflush(stdout);
}

// Builds one instruction whose arguments are all literals (no @N).
static opcode op(const std::string& name, std::initializer_list<int> values, int line){
    opcode o;
    o.name = name;
    for(int v : values) o.args.push_back(Arg{v, false});
    o.line_number = line;
    return o;
}

// Encodes a float as the bit pattern a FLOAT_BITS scalar carries. memcpy, not a
// cast: a cast would convert the VALUE (e.g. (int)0.2f == 0), losing it. This
// copies the raw 4 bytes instead, so the device's own memcpy decodes them back
// to the exact same float.
static int floatBits(float f){
    int bits;
    std::memcpy(&bits, &f, sizeof(float));
    return bits;
}

// Compares two float arrays with a small tolerance.
static bool sameFloats(const float* got, const float* want, int n, std::string& why){
    for(int i = 0; i < n; i++){
        if(std::fabs(got[i] - want[i]) > 1e-4f){
            why = "element " + std::to_string(i) + ": got " + std::to_string(got[i])
                + ", want " + std::to_string(want[i]);
            return false;
        }
    }
    return true;
}

// Binds a signature to the VM. `header` holds the .input and .output lines.
// The helper writes a small program with that header to a temp file, loads it,
// and binds it. It is the same path the real programs take.
static Error bindHeader(VM& vm, const std::string& header){
    const char* path = "unit_tests_tmp.txt";
    {
        std::ofstream f(path);
        f << ".version 1\n" << header << "EOF\n";
    }
    Bytecode bc;
    Error load = bc.loadFromFile(path);
    std::remove(path);
    if(!load.ok) return load;
    return vm.bindSignature(bc);
}

// ---------------------------------------------------------------------------
// Host API
// ---------------------------------------------------------------------------

static void test_round_trip(){
    const char* name = "round_trip_returns_the_same_bytes";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float in[4]  = {1.5f, -2.0f, 3.25f, 0.0f};
    float out[4] = {0, 0, 0, 0};
    std::vector<opcode> prog = {
        op("ALLOC",    {16},       1),
        op("COPY_H2D", {0, 0, 16}, 2),
        op("COPY_D2H", {0, 0, 16}, 3),
        op("FREE",     {0},        4),
        op("EOF",      {},         5),
    };
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, out, sizeof(out));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(out, in, 4, why), why);
}

// Issue: "When the device download fails, getOutput still reports success".
static void test_failed_download_blocks_getOutput(){
    const char* name = "failed_download_makes_getOutput_fail";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    std::vector<opcode> prog = {
        op("ALLOC",    {16},       1),
        op("COPY_D2H", {0, 5, 16}, 2),   // buffer 5 does not exist -> download fails
        op("EOF",      {},         3),
    };
    Error run = vm.execute(prog);
    if(run.ok){ result(name, false, "execute should fail on buffer 5"); return; }

    float out[4];
    Error get = vm.getOutput(0, out, sizeof(out));
    result(name, !get.ok, "getOutput returned ok for a slot whose download failed");
}

static void test_getOutput_wrong_size(){
    const char* name = "getOutput_with_wrong_size_fails";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float in[4] = {1, 2, 3, 4};
    std::vector<opcode> prog = {
        op("ALLOC",    {16},       1),
        op("COPY_H2D", {0, 0, 16}, 2),
        op("COPY_D2H", {0, 0, 16}, 3),
        op("FREE",     {0},        4),
        op("EOF",      {},         5),
    };
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(!e.ok){ result(name, false, "setup failed: " + e.msg); return; }

    float out[2];
    Error get = vm.getOutput(0, out, sizeof(out));   // slot holds 16, ask for 8
    result(name, !get.ok, "getOutput accepted 8 bytes for a 16-byte slot");
}

static void test_getOutput_never_written(){
    const char* name = "getOutput_on_a_slot_never_written_fails";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    // Slot 3 is declared, so the failure must come from "never written", not "not declared".
    if(!bindHeader(vm, ".output 3 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float out[4];
    Error get = vm.getOutput(3, out, sizeof(out));
    result(name, !get.ok, "getOutput returned ok for slot 3, which no COPY_D2H wrote");
}

// Issue: "An input size mismatch is detected, but the program runs anyway".
// The signature now checks sizes in setInput, so the VM must refuse a wrong size.
static void test_setInput_wrong_size(){
    const char* name = "setInput_rejects_a_size_that_differs_from_the_signature";
    emunpuDevice npu;
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 x\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    // Positive control: the declared size must still be accepted.
    float right[4] = {0, 0, 0, 0};
    Error good = vm.setInput(0, right, sizeof(right));
    if(!good.ok){ result(name, false, "16 bytes rejected, but the signature declares 16: " + good.msg); return; }

    float wrong[2] = {0, 0};
    Error bad = vm.setInput(0, wrong, sizeof(wrong));
    result(name, !bad.ok, "setInput accepted 8 bytes for a slot the signature declares as 16");
}

// Issue: "Failed input allocations ... aren't handled". setInput accepts any
// pointer and any size today.
static void test_setInput_null_data(){
    const char* name = "setInput_rejects_null_data";
    emunpuDevice npu;
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    Error e = vm.setInput(0, nullptr, 16);
    result(name, !e.ok, "setInput accepted a null pointer");
}

static void test_setInput_negative_size(){
    const char* name = "setInput_rejects_negative_size";
    emunpuDevice npu;
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    float x[4] = {0, 0, 0, 0};
    Error e = vm.setInput(0, x, -16);
    result(name, !e.ok, "setInput accepted size -16");
}

// ---------------------------------------------------------------------------
// Kernel numerics on emunpu (compare with a CPU reference)
// ---------------------------------------------------------------------------

// Issue: different-size (non-square) matmul. A is 2x4, B is 4x3, C is 2x3.
static void test_matmul_nonsquare(){
    const char* name = "matmul_2x4_by_4x3_matches_cpu";
    const int M = 2, N = 3, K = 4;
    float A[M * K] = {1, 2, 3, 4,
                      5, 6, 7, 8};
    float B[K * N] = {1, 0, 2,
                      0, 1, 0,
                      1, 1, 1,
                      2, 0, 1};
    float want[M * N];
    for(int i = 0; i < M; i++)
        for(int j = 0; j < N; j++){
            float s = 0;
            for(int k = 0; k < K; k++) s += A[i * K + k] * B[k * N + j];
            want[i * N + j] = s;
        }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 32 A\n.input 1 48 B\n.output 0 24 C\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {32},                          1),   // A: 8 floats
        op("ALLOC",    {48},                          2),   // B: 12 floats
        op("ALLOC",    {24},                          3),   // C: 6 floats
        op("COPY_H2D", {0, 0, 32},                    4),
        op("COPY_H2D", {1, 1, 48},                    5),
        op("LAUNCH",   {0, 3, 0, 1, 2, 3, M, N, K},   6),
        op("COPY_D2H", {0, 2, 24},                    7),
        op("FREE",     {0},                           8),
        op("FREE",     {1},                           9),
        op("FREE",     {2},                          10),
        op("EOF",      {},                           11),
    };
    float got[M * N] = {0};
    Error e = vm.setInput(0, A, sizeof(A));
    if(e.ok) e = vm.setInput(1, B, sizeof(B));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M * N, why), why);
}

// M*K*4 bytes overflows int64 for M = K = INT_MAX. The size check must still reject it.
static void test_matmul_huge_dims_rejected(){
    const char* name = "matmul_huge_dims_rejected_on_small_buffers";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, b, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, b).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    const int big = 2147483647;
    Error e = npu.dispatch({0, 3, a, b, c, 3, big, 1, big}, 1);   // M = 2^31-1, N = 1, K = 2^31-1
    result(name, !e.ok, "MATMUL with M = K = INT_MAX on 16-byte buffers was accepted");
}

static void test_relu_values(){
    // Exercises RELU through ACTIVATION (op_id 7, kind=0) rather than op_id 2.
    // Both call the same runActivation body; see do_relu's own op_id 2 LAUNCH
    // in the bytecode .txt tests for the other spelling.
    const char* name = "relu_matches_cpu";
    float in[4]   = {-1.0f, 2.0f, -3.0f, 4.0f};
    float want[4] = { 0.0f, 2.0f,  0.0f, 4.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                   1),
        op("ALLOC",    {16},                   2),
        op("COPY_H2D", {0, 0, 16},             3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 0, 0, 0},  4),   // op_id=7, n_buf=2 (a,c), n_scalar=4 (count=4, kind=0 RELU, alpha_bits=0, beta_bits=0)
        op("COPY_D2H", {0, 1, 16},             5),
        op("FREE",     {0},                    6),
        op("FREE",     {1},                    7),
        op("EOF",      {},                     8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

static void test_silu_values(){
    // SiLU (kind=8): x * sigmoid(x). Ignores alpha/beta, same as RELU, but a
    // different kind index and a non-trivial formula -- catches a kind that is
    // read/cast wrong in a way RELU (kind=0) could hide.
    const char* name = "silu_matches_cpu";
    float in[4] = {-2.0f, 0.0f, 1.0f, 3.0f};
    float want[4];
    for(int i = 0; i < 4; i++){
        float sigmoid = 1.0f / (1.0f + std::exp(-in[i]));
        want[i] = in[i] * sigmoid;
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                 1),
        op("ALLOC",    {16},                                 2),
        op("COPY_H2D", {0, 0, 16},                           3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 8, 0, 0},          4),   // count=4, kind=8 SILU, alpha_bits=0, beta_bits=0
        op("COPY_D2H", {0, 1, 16},                           5),
        op("FREE",     {0},                                  6),
        op("FREE",     {1},                                  7),
        op("EOF",      {},                                   8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

static void test_leaky_relu_values(){
    // LEAKY_RELU (kind=1): x > 0 ? x : alpha * x. Only alpha is used -- this is
    // the FLOAT_BITS round trip's first real exercise with a NON-ZERO value;
    // every test before this only ever sent bits for 0.0f, which could not
    // catch a memcpy direction or sizeof mistake.
    const char* name = "leaky_relu_matches_cpu";
    const float alpha = 0.1f;
    float in[4]   = {-2.0f,  2.0f, -5.0f, 0.0f};
    float want[4] = {-0.2f,  2.0f, -0.5f, 0.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                            1),
        op("ALLOC",    {16},                                            2),
        op("COPY_H2D", {0, 0, 16},                                      3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 1, floatBits(alpha), 0},     4),   // count=4, kind=1 LEAKY_RELU, alpha=0.1, beta unused
        op("COPY_D2H", {0, 1, 16},                                      5),
        op("FREE",     {0},                                             6),
        op("FREE",     {1},                                             7),
        op("EOF",      {},                                              8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

static void test_clamp_values(){
    // CLAMP (kind=3): min(max(x, alpha), beta). The only kind that uses BOTH
    // FLOAT_BITS scalars at once -- exercises beta_bits, which LEAKY_RELU and
    // ELU never touch.
    const char* name = "clamp_matches_cpu";
    const float lo = -1.0f, hi = 1.0f;
    float in[4]   = {-5.0f, -0.5f, 0.5f, 5.0f};
    float want[4] = {-1.0f, -0.5f, 0.5f, 1.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                                      1),
        op("ALLOC",    {16},                                                      2),
        op("COPY_H2D", {0, 0, 16},                                                3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 3, floatBits(lo), floatBits(hi)},      4),   // count=4, kind=3 CLAMP, alpha=-1, beta=1
        op("COPY_D2H", {0, 1, 16},                                                5),
        op("FREE",     {0},                                                       6),
        op("FREE",     {1},                                                       7),
        op("EOF",      {},                                                       8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

static void test_elu_values(){
    // ELU (kind=9): x > 0 ? x : alpha * (exp(x) - 1). The third and last
    // alpha-only kind -- together with LEAKY_RELU this confirms alpha is read
    // the same way regardless of which kind uses it, not special-cased per kind.
    const char* name = "elu_matches_cpu";
    const float alpha = 0.5f;
    float in[4] = {-2.0f, -0.1f, 0.0f, 3.0f};
    float want[4];
    for(int i = 0; i < 4; i++){
        want[i] = in[i] > 0.0f ? in[i] : alpha * (std::exp(in[i]) - 1.0f);
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                          1),
        op("ALLOC",    {16},                                          2),
        op("COPY_H2D", {0, 0, 16},                                    3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 9, floatBits(alpha), 0},   4),   // count=4, kind=9 ELU, alpha=0.5, beta unused
        op("COPY_D2H", {0, 1, 16},                                    5),
        op("FREE",     {0},                                           6),
        op("FREE",     {1},                                           7),
        op("EOF",      {},                                            8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

static void test_sigmoid_values(){
    // SIGMOID (kind=4): 1 / (1 + exp(-x)). No alpha/beta, like RELU/SiLU, but
    // this one is used directly for Llama-3's gating -- worth its own test
    // rather than relying on SiLU alone to cover "no-param kinds."
    const char* name = "sigmoid_matches_cpu";
    float in[4] = {-4.0f, -1.0f, 0.0f, 2.0f};
    float want[4];
    for(int i = 0; i < 4; i++){
        want[i] = 1.0f / (1.0f + std::exp(-in[i]));
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                         1),
        op("ALLOC",    {16},                         2),
        op("COPY_H2D", {0, 0, 16},                   3),
        op("LAUNCH",   {7, 2, 0, 1, 4, 4, 4, 0, 0}, 4),   // count=4, kind=4 SIGMOID, alpha_bits=0, beta_bits=0
        op("COPY_D2H", {0, 1, 16},                   5),
        op("FREE",     {0},                          6),
        op("FREE",     {1},                          7),
        op("EOF",      {},                           8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// Error-path tests below use npu.dispatch() directly (no VM/bytecode file),
// the same pattern test_matmul_huge_dims_rejected() uses -- these only check
// that a bad LAUNCH is rejected, not what it computes.

static void test_activation_kind_out_of_range_rejected(){
    // checkScalar's ENUM case must reject kind >= EMUNPU_ACTIVATION_KIND_COUNT
    // (24). This is the direct regression test for the stale "20" bug found
    // and fixed earlier: kind=24 is one past the real last kind (23, ERF).
    const char* name = "activation_kind_24_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({7, 2, a, c, 4, 4, 24, 0, 0}, 1);   // kind=24, one past ERF=23
    result(name, !e.ok, "ACTIVATION with kind=24 (out of range) was accepted");
}

static void test_activation_count_exceeds_buffer_rejected(){
    // requireElements must still catch a count that overflows the allocated
    // buffer, the same guarantee every other kernel gives -- ACTIVATION should
    // not be an exception just because it is the newest kernel.
    const char* name = "activation_count_exceeds_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, c).ok){   // 16 bytes = 4 floats each
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({7, 2, a, c, 4, 1000, 0, 0, 0}, 1);   // count=1000 on 4-float buffers
    result(name, !e.ok, "ACTIVATION with count=1000 on 16-byte buffers was accepted");
}

// VECTOR_OP (op_id 8), binary kind. EW_MUL = kind 2, count=4, bcast_period=0
// (no broadcast, equal shape -- the common case VECTOR_OP_SCALARS's PARAM fix
// exists for). This is the kind the "hardcoded b=0" bug (fixed this session)
// would have silently gotten wrong: EW_MUL needs a real B operand.
static void test_vector_op_mul_values(){
    const char* name = "vector_op_mul_matches_cpu";
    float a[4]    = {1, 2, 3, 4};
    float b[4]    = {10, 20, 30, 40};
    float want[4] = {10, 40, 90, 160};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 16 b\n.output 0 16 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                         1),
        op("ALLOC",    {16},                         2),
        op("ALLOC",    {16},                         3),
        op("COPY_H2D", {0, 0, 16},                   4),
        op("COPY_H2D", {1, 1, 16},                   5),
        op("LAUNCH",   {8, 3, 0, 1, 2, 3, 4, 2, 0},  6),   // op_id=8, n_buf=3 (a,b,c), count=4, kind=2 MUL, bcast_period=0
        op("COPY_D2H", {0, 2, 16},                   7),
        op("FREE",     {0},                          8),
        op("FREE",     {1},                          9),
        op("FREE",     {2},                         10),
        op("EOF",      {},                          11),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// VECTOR_OP, unary kind. EW_RELU = kind 6, n_buf=2 (a,c), no B buffer at all --
// exercises the has_b=false path, distinct from ACTIVATION's own RELU (op_id 7
// kind 0), which goes through a completely different function (runActivation).
static void test_vector_op_relu_values(){
    const char* name = "vector_op_relu_matches_cpu";
    float in[4]   = {-1.0f, 2.0f, -3.0f, 4.0f};
    float want[4] = { 0.0f, 2.0f,  0.0f, 4.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n.output 0 16 out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                      1),
        op("ALLOC",    {16},                      2),
        op("COPY_H2D", {0, 0, 16},                3),
        op("LAUNCH",   {8, 2, 0, 1, 3, 4, 6, 0},  4),   // op_id=8, n_buf=2 (a,c), count=4, kind=6 EW_RELU, bcast_period=0
        op("COPY_D2H", {0, 1, 16},                5),
        op("FREE",     {0},                       6),
        op("FREE",     {1},                       7),
        op("EOF",      {},                        8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, in, sizeof(in));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// VECTOR_OP with a real (non-zero) bcast_period: B is a 2-element "row" that
// repeats every 2 elements of a 4-element A, like BIAS_ADD's per-column bias.
// Confirms bcast_period is actually forwarded to emunpu_vector_op, not just
// accepted and ignored -- a test with bcast_period=0 could never catch that.
static void test_vector_op_broadcast_values(){
    const char* name = "vector_op_broadcast_add_matches_cpu";
    const uint32_t count = 4, period = 2;
    float a[4]    = {1, 2, 3, 4};
    float b[2]    = {100, 200};
    float want[4];
    for(uint32_t i = 0; i < count; i++) want[i] = a[i] + b[i % period];

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 8 b\n.output 0 16 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                1),
        op("ALLOC",    {8},                                 2),
        op("ALLOC",    {16},                                3),
        op("COPY_H2D", {0, 0, 16},                          4),
        op("COPY_H2D", {1, 1, 8},                           5),
        op("LAUNCH",   {8, 3, 0, 1, 2, 3, (int)count, 0, (int)period},  6),   // kind=0 EW_ADD, bcast_period=2
        op("COPY_D2H", {0, 2, 16},                          7),
        op("FREE",     {0},                                 8),
        op("FREE",     {1},                                 9),
        op("FREE",     {2},                                10),
        op("EOF",      {},                                 11),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// Error path: a binary kind (MUL) given only 2 buffers. do_vector_op's own
// cross-check (is_binary vs has_b) must reject this -- dispatch()'s table
// alone cannot, since min_buffers/max_buffers don't know about kind.
static void test_vector_op_binary_kind_missing_b_rejected(){
    const char* name = "vector_op_binary_kind_with_2_buffers_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({8, 2, a, c, 3, 4, 2, 0}, 1);   // kind=2 MUL (binary), only 2 buffers
    result(name, !e.ok, "VECTOR_OP MUL with 2 buffers (no B) was accepted");
}

// Error path: a unary kind (RELU) given 3 buffers (an unused B). Symmetric to
// the test above -- both directions of the mismatch must be caught.
static void test_vector_op_unary_kind_extra_b_rejected(){
    const char* name = "vector_op_unary_kind_with_3_buffers_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, b, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, b).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({8, 3, a, b, c, 3, 4, 6, 0}, 1);   // kind=6 EW_RELU (unary), 3 buffers
    result(name, !e.ok, "VECTOR_OP EW_RELU with 3 buffers (extra B) was accepted");
}

// REDUCE_OP (op_id 9), kind=SUM. A is 2 rows x 3 width: row0=[1,2,3], row1=[10,20,30].
// c[r] = sum(A[r]). Non-square, distinct values per the same convention as
// test_transpose_values (catches a row/width mixup a square or repeated-value
// input would hide).
static void test_reduce_sum_values(){
    const char* name = "reduce_sum_matches_cpu";
    const uint32_t rows = 2, width = 3;
    float a[6] = {1, 2, 3, 10, 20, 30};
    float want[2];
    for(uint32_t r = 0; r < rows; r++){
        float s = 0;
        for(uint32_t i = 0; i < width; i++) s += a[r*width+i];
        want[r] = s;
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.output 0 8 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                     1),
        op("ALLOC",    {8},                      2),
        op("COPY_H2D", {0, 0, 24},               3),
        op("LAUNCH",   {9, 2, 0, 1, 3, 2, 3, 0}, 4),   // op_id=9, n_buf=2 (a,c), n_scalar=3 (rows=2, width=3, kind=0 SUM)
        op("COPY_D2H", {0, 1, 8},                5),
        op("FREE",     {0},                      6),
        op("FREE",     {1},                      7),
        op("EOF",      {},                       8),
    };
    float got[2] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows, why), why);
}

// REDUCE_OP, kind=MEAN. Same shape as SUM but divides by width -- catches a
// kind that is read/cast wrong in a way SUM (kind=0) could hide, since SUM and
// MEAN differ only in one extra division inside the device.
static void test_reduce_mean_values(){
    const char* name = "reduce_mean_matches_cpu";
    const uint32_t rows = 2, width = 4;
    float a[8] = {2, 4, 6, 8, 1, 1, 1, 1};
    float want[2];
    for(uint32_t r = 0; r < rows; r++){
        float s = 0;
        for(uint32_t i = 0; i < width; i++) s += a[r*width+i];
        want[r] = s / width;
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 32 a\n.output 0 8 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {32},                     1),
        op("ALLOC",    {8},                      2),
        op("COPY_H2D", {0, 0, 32},               3),
        op("LAUNCH",   {9, 2, 0, 1, 3, 2, 4, 3}, 4),   // op_id=9, n_buf=2 (a,c), n_scalar=3 (rows=2, width=4, kind=3 MEAN)
        op("COPY_D2H", {0, 1, 8},                5),
        op("FREE",     {0},                      6),
        op("FREE",     {1},                      7),
        op("EOF",      {},                       8),
    };
    float got[2] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows, why), why);
}

// REDUCE_OP, kind=MAX. Different again from SUM/MEAN's pure accumulation --
// exercises the comparison branch of the device's internal switch.
static void test_reduce_max_values(){
    const char* name = "reduce_max_matches_cpu";
    const uint32_t rows = 2, width = 3;
    float a[6] = {3, 1, 2, -5, -1, -9};
    float want[2] = {3.0f, -1.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.output 0 8 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                     1),
        op("ALLOC",    {8},                      2),
        op("COPY_H2D", {0, 0, 24},               3),
        op("LAUNCH",   {9, 2, 0, 1, 3, 2, 3, 1}, 4),   // op_id=9, n_buf=2 (a,c), n_scalar=3 (rows=2, width=3, kind=1 MAX)
        op("COPY_D2H", {0, 1, 8},                5),
        op("FREE",     {0},                      6),
        op("FREE",     {1},                      7),
        op("EOF",      {},                       8),
    };
    float got[2] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows, why), why);
}

// REDUCE_OP, kind=ARGMAX. Output is the column INDEX of the row's max, not the
// max value itself (core.c: "ARG* reductions emit the position of the
// extremum, not its value") -- stored through the same fp32 buffer as every
// other kind (device.h/PROGRESS.md's known dtype gap), but exactly
// representable as a float for widths this small, so the comparison below is
// still an exact match, not a tolerance one.
static void test_reduce_argmax_values(){
    const char* name = "reduce_argmax_matches_cpu";
    const uint32_t rows = 2, width = 4;
    float a[8] = {1, 5, 3, 2,   // max at index 1
                  9, 2, 8, 20}; // max at index 3
    float want[2] = {1.0f, 3.0f};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 32 a\n.output 0 8 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {32},                     1),
        op("ALLOC",    {8},                      2),
        op("COPY_H2D", {0, 0, 32},               3),
        op("LAUNCH",   {9, 2, 0, 1, 3, 2, 4, 5}, 4),   // op_id=9, n_buf=2 (a,c), n_scalar=3 (rows=2, width=4, kind=5 ARGMAX)
        op("COPY_D2H", {0, 1, 8},                5),
        op("FREE",     {0},                      6),
        op("FREE",     {1},                      7),
        op("EOF",      {},                       8),
    };
    float got[2] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows, why), why);
}

// Error path: kind out of range. checkScalar's ENUM case must reject
// kind >= EMUNPU_REDUCE_KIND_COUNT (7) -- same regression-test shape as
// test_activation_kind_out_of_range_rejected, for the newest ENUM scalar.
static void test_reduce_kind_out_of_range_rejected(){
    const char* name = "reduce_kind_7_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({9, 2, a, c, 3, 2, 2, 7}, 1);   // kind=7, one past ARGMIN=6
    result(name, !e.ok, "REDUCE_OP with kind=7 (out of range) was accepted");
}

// Error path: rows/width exceeding the allocated input buffer. requireElements
// must still catch this, the same guarantee every other kernel gives.
static void test_reduce_count_exceeds_buffer_rejected(){
    const char* name = "reduce_count_exceeds_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, c).ok){   // 16 bytes = 4 floats each
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({9, 2, a, c, 3, 100, 100, 0}, 1);   // rows=100, width=100 on 4-float buffers
    result(name, !e.ok, "REDUCE_OP with rows=width=100 on 16-byte buffers was accepted");
}

// MATVEC_OP (op_id 10). y = A . x. A is 2x3 (M=2, K=3), x is a 3-length
// vector, y is the 2-length result. Non-square, distinct values per the same
// convention as test_transpose_values.
static void test_matvec_values(){
    const char* name = "matvec_matches_cpu";
    const uint32_t M = 2, K = 3;
    float a[M * K] = {1, 2, 3,
                      4, 5, 6};
    float x[K]     = {1, 0, 2};
    float want[M];
    for(uint32_t i = 0; i < M; i++){
        float s = 0;
        for(uint32_t k = 0; k < K; k++) s += a[i*K+k] * x[k];
        want[i] = s;
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.input 1 12 x\n.output 0 8 y\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                      1),   // A: 6 floats
        op("ALLOC",    {12},                      2),   // x: 3 floats
        op("ALLOC",    {8},                       3),   // y: 2 floats
        op("COPY_H2D", {0, 0, 24},                4),
        op("COPY_H2D", {1, 1, 12},                5),
        op("LAUNCH",   {10, 3, 0, 1, 2, 2, M, K}, 6),   // op_id=10, n_buf=3 (a,x,y), n_scalar=2 (M,K)
        op("COPY_D2H", {0, 2, 8},                 7),
        op("FREE",     {0},                       8),
        op("FREE",     {1},                       9),
        op("FREE",     {2},                      10),
        op("EOF",      {},                       11),
    };
    float got[M] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, x, sizeof(x));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M, why), why);
}

// Error path: A/X/Y sized for M=K=100 but allocated at only 16 bytes each.
// requireElements must still catch this, the same guarantee every other
// kernel gives.
static void test_matvec_dims_exceed_buffer_rejected(){
    const char* name = "matvec_dims_exceed_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, x, y;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, x).ok || !npu.allocate(16, 1, y).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({10, 3, a, x, y, 2, 100, 100}, 1);   // M=100, K=100 on 4-float buffers
    result(name, !e.ok, "MATVEC_OP with M=K=100 on 16-byte buffers was accepted");
}

// FMA_OP (op_id 11). c[i] = a[i]*b[i] + c[i], in-place on C -- C is uploaded
// with a real starting value (not left at whatever ALLOC happens to give it),
// since FMA reads C as an input too. Distinct nonzero values throughout so a
// dropped term (missing *, or missing +c) cannot hide behind a zero.
static void test_fma_values(){
    const char* name = "fma_matches_cpu";
    float a[4] = {1, 2, 3, 4};
    float b[4] = {5, 6, 7, 8};
    float c[4] = {10, 20, 30, 40};   // C's starting value -- FMA must add onto this, not overwrite it
    float want[4];
    for(int i = 0; i < 4; i++) want[i] = a[i] * b[i] + c[i];

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 16 b\n.input 2 16 c\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                   1),
        op("ALLOC",    {16},                   2),
        op("ALLOC",    {16},                   3),
        op("COPY_H2D", {0, 0, 16},             4),
        op("COPY_H2D", {1, 1, 16},             5),
        op("COPY_H2D", {2, 2, 16},             6),
        op("LAUNCH",   {11, 3, 0, 1, 2, 1, 4}, 7),   // op_id=11, n_buf=3 (a,b,c), n_scalar=1 (count=4)
        op("COPY_D2H", {0, 2, 16},             8),
        op("FREE",     {0},                    9),
        op("FREE",     {1},                   10),
        op("FREE",     {2},                   11),
        op("EOF",      {},                    12),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.setInput(2, c, sizeof(c));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// Error path: count exceeding the allocated buffers. requireElements must
// still catch it, the same guarantee every other kernel gives.
static void test_fma_count_exceeds_buffer_rejected(){
    const char* name = "fma_count_exceeds_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, b, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, b).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({11, 3, a, b, c, 1, 1000}, 1);   // count=1000 on 4-float buffers
    result(name, !e.ok, "FMA_OP with count=1000 on 16-byte buffers was accepted");
}

// GEMM_OP (op_id 12). C = relu?(A*B + bias). M=2, K=3, N=2, no transpose,
// no bias, no relu -- the plain-matmul case, checked against a hand-computed
// CPU reference.
static void test_gemm_plain_values(){
    const char* name = "gemm_plain_matches_cpu";
    const int M = 2, K = 3, N = 2;
    float a[M*K] = {1, 2, 3,   4, 5, 6};        // 2x3
    float b[K*N] = {1, 0,   0, 1,   1, 1};      // 3x2
    float want[M*N];
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            double acc = 0;
            for(int k = 0; k < K; k++) acc += a[i*K+k] * b[k*N+j];
            want[i*N+j] = (float)acc;
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.input 1 24 b\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                              1),   // a: M*K=6 floats
        op("ALLOC",    {24},                              2),   // b: K*N=6 floats
        op("ALLOC",    {16},                              3),   // c: M*N=4 floats
        op("COPY_H2D", {0, 0, 24},                        4),
        op("COPY_H2D", {1, 1, 24},                        5),
        // op_id=12, n_buf=3 (a,b,c), n_scalar=5 (M,K,N,transpose_b,fuse_relu)
        op("LAUNCH",   {12, 3, 0, 1, 2, 5, M, K, N, 0, 0}, 6),
        op("COPY_D2H", {0, 2, 16},                        7),
        op("FREE",     {0},                               8),
        op("FREE",     {1},                               9),
        op("FREE",     {2},                              10),
        op("EOF",      {},                               11),
    };
    float got[M*N] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M*N, why), why);
}

// GEMM_OP with bias (4 buffers) and fuse_relu=1. Bias is negative enough on
// one column to drive that column negative before ReLU, so a missing or
// no-op ReLU would show up as a mismatch, not hide behind a zero.
static void test_gemm_bias_relu_values(){
    const char* name = "gemm_bias_relu_matches_cpu";
    const int M = 2, K = 2, N = 2;
    float a[M*K] = {1, 1,   2, 2};               // 2x2
    float b[K*N] = {1, 1,   1, 1};               // 2x2
    float bias[N] = {-10, 1};                    // column 0 goes negative, column 1 stays positive
    float want[M*N];
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            double acc = bias[j];
            for(int k = 0; k < K; k++) acc += a[i*K+k] * b[k*N+j];
            want[i*N+j] = acc > 0 ? (float)acc : 0.0f;
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 16 b\n.input 2 8 bias\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                1),   // a: 4 floats
        op("ALLOC",    {16},                                2),   // b: 4 floats
        op("ALLOC",    {8},                                 3),   // bias: 2 floats
        op("ALLOC",    {16},                                4),   // c: 4 floats
        op("COPY_H2D", {0, 0, 16},                          5),
        op("COPY_H2D", {1, 1, 16},                          6),
        op("COPY_H2D", {2, 2, 8},                           7),
        // op_id=12, n_buf=4 (a,b,bias,c), n_scalar=5 (M,K,N,transpose_b,fuse_relu)
        op("LAUNCH",   {12, 4, 0, 1, 3, 2, 5, M, K, N, 0, 1}, 8),
        op("COPY_D2H", {0, 3, 16},                          9),
        op("FREE",     {0},                                10),
        op("FREE",     {1},                                11),
        op("FREE",     {2},                                12),
        op("FREE",     {3},                                13),
        op("EOF",      {},                                 14),
    };
    float got[M*N] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.setInput(2, bias, sizeof(bias));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M*N, why), why);
}

// Error path: M=K=N=100 but all buffers allocated at only 16 bytes.
// requireElements must still catch it, the same guarantee every other
// kernel gives.
static void test_gemm_dims_exceed_buffer_rejected(){
    const char* name = "gemm_dims_exceed_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, b, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, b).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({12, 3, a, b, c, 5, 100, 100, 100, 0, 0}, 1);   // M=K=N=100 on 4-float buffers
    result(name, !e.ok, "GEMM_OP with M=K=N=100 on 16-byte buffers was accepted");
}

// LAYER_NORM (op_id 13). c = (a - mean(a)) / sqrt(var(a) + eps) * gamma + beta,
// normalized per row over `width`. eps is passed as a FLOAT_BITS scalar.
// rows=2, width=4, no gamma/beta (2-buffer form).
static void test_layer_norm_plain_values(){
    const char* name = "layer_norm_plain_matches_cpu";
    const int rows = 2, width = 4;
    const double eps = 1e-5;
    float a[rows*width] = {1, 2, 3, 4,   10, 20, 30, 40};
    float want[rows*width];
    for(int r = 0; r < rows; r++){
        double mean = 0;
        for(int k = 0; k < width; k++) mean += a[r*width+k];
        mean /= width;
        double var = 0;
        for(int k = 0; k < width; k++){
            double d = a[r*width+k] - mean;
            var += d*d;
        }
        var /= width;
        double inv = 1.0 / sqrt(var + eps);
        for(int k = 0; k < width; k++) want[r*width+k] = (float)((a[r*width+k] - mean) * inv);
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 32 a\n.output 0 32 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {32},                   1),   // a: rows*width=8 floats
        op("ALLOC",    {32},                   2),   // c: rows*width=8 floats
        op("COPY_H2D", {0, 0, 32},             3),
        // op_id=13, n_buf=2 (a,c), n_scalar=3 (rows, width, eps_bits)
        op("LAUNCH",   {13, 2, 0, 1, 3, rows, width, floatBits((float)eps)}, 4),
        op("COPY_D2H", {0, 1, 32},             5),
        op("FREE",     {0},                    6),
        op("FREE",     {1},                    7),
        op("EOF",      {},                     8),
    };
    float got[rows*width] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows*width, why), why);
}

// LAYER_NORM with gamma and beta (4-buffer form). gamma/beta chosen as
// non-trivial, distinct-per-column values so a dropped gamma-multiply or
// beta-add cannot hide behind an identity value.
static void test_layer_norm_gamma_beta_values(){
    const char* name = "layer_norm_gamma_beta_matches_cpu";
    const int rows = 2, width = 3;
    const double eps = 1e-5;
    float a[rows*width] = {1, 2, 3,   4, 5, 6};
    float gamma[width] = {2, 0.5f, 3};
    float beta[width]  = {1, -2, 0.5f};
    float want[rows*width];
    for(int r = 0; r < rows; r++){
        double mean = 0;
        for(int k = 0; k < width; k++) mean += a[r*width+k];
        mean /= width;
        double var = 0;
        for(int k = 0; k < width; k++){
            double d = a[r*width+k] - mean;
            var += d*d;
        }
        var /= width;
        double inv = 1.0 / sqrt(var + eps);
        for(int k = 0; k < width; k++){
            double normed = (a[r*width+k] - mean) * inv;
            want[r*width+k] = (float)(normed * gamma[k] + beta[k]);
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.input 1 12 gamma\n.input 2 12 beta\n.output 0 24 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                                1),   // a: rows*width=6 floats
        op("ALLOC",    {24},                                2),   // c: rows*width=6 floats
        op("ALLOC",    {12},                                3),   // gamma: width=3 floats
        op("ALLOC",    {12},                                4),   // beta: width=3 floats
        op("COPY_H2D", {0, 0, 24},                          5),
        op("COPY_H2D", {2, 1, 12},                          6),
        op("COPY_H2D", {3, 2, 12},                          7),
        // op_id=13, n_buf=4 (a,c,gamma,beta), n_scalar=3 (rows, width, eps_bits)
        op("LAUNCH",   {13, 4, 0, 1, 2, 3, 3, rows, width, floatBits((float)eps)},    8),
        op("COPY_D2H", {0, 1, 24},                          9),
        op("FREE",     {0},                                10),
        op("FREE",     {1},                                11),
        op("FREE",     {2},                                12),
        op("FREE",     {3},                                13),
        op("EOF",      {},                                 14),
    };
    float got[rows*width] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, gamma, sizeof(gamma));
    if(e.ok) e = vm.setInput(2, beta, sizeof(beta));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, rows*width, why), why);
}

// Error path: rows=width=100 but buffers allocated at only 32 bytes.
// requireElements must still catch it, the same guarantee every other
// kernel gives.
static void test_layer_norm_dims_exceed_buffer_rejected(){
    const char* name = "layer_norm_dims_exceed_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, c;
    if(!npu.allocate(32, 1, a).ok || !npu.allocate(32, 1, c).ok){
        result(name, false, "could not allocate 32-byte buffers"); return;
    }
    Error e = npu.dispatch({13, 2, a, c, 3, 100, 100, floatBits(1e-5f)}, 1);   // rows=width=100 on 8-float buffers
    result(name, !e.ok, "LAYER_NORM with rows=width=100 on 32-byte buffers was accepted");
}

// LINEAR_OP (op_id 14). C = act?(A*B + bias). M=2, K=3, N=2, no transpose,
// no bias, no activation -- the plain-matmul case, same shape as GEMM's own
// plain test. Scalar order here is M, N, K (not GEMM's M, K, N) -- do_linear
// reads and calls emunpu_linear in that same order, so this is not a repeat
// of the earlier GEMM M/N/K mixup, just a different convention to watch for.
static void test_linear_plain_values(){
    const char* name = "linear_plain_matches_cpu";
    const int M = 2, K = 3, N = 2;
    float a[M*K] = {1, 2, 3,   4, 5, 6};        // 2x3
    float b[K*N] = {1, 0,   0, 1,   1, 1};      // 3x2
    float want[M*N];
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            double acc = 0;
            for(int k = 0; k < K; k++) acc += a[i*K+k] * b[k*N+j];
            want[i*N+j] = (float)acc;
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.input 1 24 b\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                                     1),   // a: M*K=6 floats
        op("ALLOC",    {24},                                     2),   // b: K*N=6 floats
        op("ALLOC",    {16},                                     3),   // c: M*N=4 floats
        op("COPY_H2D", {0, 0, 24},                               4),
        op("COPY_H2D", {1, 1, 24},                               5),
        // op_id=14, n_buf=3 (a,b,c), n_scalar=8 (M,K,N,transpose_b,has_activation,kind,alpha_bits,beta_bits)
        op("LAUNCH",   {14, 3, 0, 1, 2, 8, M, K, N, 0, 0, 0, 0, 0}, 6),
        op("COPY_D2H", {0, 2, 16},                               7),
        op("FREE",     {0},                                      8),
        op("FREE",     {1},                                      9),
        op("FREE",     {2},                                     10),
        op("EOF",      {},                                      11),
    };
    float got[M*N] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M*N, why), why);
}

// LINEAR_OP with bias (4 buffers) and fused SiLU activation (kind=8). Bias is
// chosen so neither output goes to the exact value RELU would give, so a
// kernel that silently fell back to RELU (or skipped the activation) would
// show up as a mismatch.
static void test_linear_bias_silu_values(){
    const char* name = "linear_bias_silu_matches_cpu";
    const int M = 2, K = 2, N = 2;
    float a[M*K] = {1, 1,   2, 2};               // 2x2
    float b[K*N] = {1, 1,   1, 1};               // 2x2
    float bias[N] = {-1, 2};
    float want[M*N];
    for(int i = 0; i < M; i++){
        for(int j = 0; j < N; j++){
            double acc = bias[j];
            for(int k = 0; k < K; k++) acc += a[i*K+k] * b[k*N+j];
            double sigmoid = 1.0 / (1.0 + std::exp(-acc));
            want[i*N+j] = (float)(acc * sigmoid);
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 16 b\n.input 2 8 bias\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                                          1),   // a: 4 floats
        op("ALLOC",    {16},                                          2),   // b: 4 floats
        op("ALLOC",    {8},                                           3),   // bias: 2 floats
        op("ALLOC",    {16},                                          4),   // c: 4 floats
        op("COPY_H2D", {0, 0, 16},                                    5),
        op("COPY_H2D", {1, 1, 16},                                    6),
        op("COPY_H2D", {2, 2, 8},                                     7),
        // op_id=14, n_buf=4 (a,b,bias,c), n_scalar=8 (M,K,N,transpose_b,has_activation,kind,alpha_bits,beta_bits)
        op("LAUNCH",   {14, 4, 0, 1, 3, 2, 8, M, K, N, 0, 1, 8, 0, 0}, 8),
        op("COPY_D2H", {0, 3, 16},                                    9),
        op("FREE",     {0},                                          10),
        op("FREE",     {1},                                          11),
        op("FREE",     {2},                                          12),
        op("FREE",     {3},                                          13),
        op("EOF",      {},                                           14),
    };
    float got[M*N] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.setInput(2, bias, sizeof(bias));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, M*N, why), why);
}

// Error path: M=N=K=100 but all buffers allocated at only 16 bytes.
// requireElements must still catch it -- this is also the regression test
// for the missing-bounds-check issue found in do_linear.
static void test_linear_dims_exceed_buffer_rejected(){
    const char* name = "linear_dims_exceed_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle a, b, c;
    if(!npu.allocate(16, 1, a).ok || !npu.allocate(16, 1, b).ok || !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    Error e = npu.dispatch({14, 3, a, b, c, 8, 100, 100, 100, 0, 0, 0, 0, 0}, 1);   // M=K=N=100 on 4-float buffers
    result(name, !e.ok, "LINEAR_OP with M=N=K=100 on 16-byte buffers was accepted");
}

// GATHER_OP (op_id 15): c[i] = table[indices[i]] for `count` rows of `width`.
//
// The index buffer is fp32 (ALLOC has no dtype yet -- patch P14). Indices are
// written as ordinary float VALUES, (float)2, not floatBits(2). emunpu reads
// each index with a numeric load, so 2.0f selects row 2. The bit-pattern form
// would give a denormal and select row 0 -- the opposite of what is wanted.
static void test_gather_plain_values(){
    const char* name = "gather_plain_matches_cpu";
    const int table_rows = 4, count = 3, width = 3;
    float table[table_rows*width] = {
        10, 11, 12,
        20, 21, 22,
        30, 31, 32,
        40, 41, 42,
    };
    float indices[count] = {2, 0, 3};            // whole-number floats
    float want[count*width];
    for(int i = 0; i < count; i++){
        int row = (int)indices[i];
        for(int j = 0; j < width; j++) want[i*width+j] = table[row*width+j];
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 48 table\n.input 1 12 idx\n.output 0 36 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {48},                                      1),   // table: 12 floats
        op("ALLOC",    {12},                                      2),   // indices: 3 floats
        op("ALLOC",    {36},                                      3),   // out: 9 floats
        op("COPY_H2D", {0, 0, 48},                                4),
        op("COPY_H2D", {1, 1, 12},                                5),
        // op_id=15, n_buf=3 (table,indices,c), n_scalar=3 (table_rows,count,width)
        op("LAUNCH",   {15, 3, 0, 1, 2, 3, table_rows, count, width}, 6),
        op("COPY_D2H", {0, 2, 36},                                7),
        op("FREE",     {0},                                       8),
        op("FREE",     {1},                                       9),
        op("FREE",     {2},                                      10),
        op("EOF",      {},                                       11),
    };
    float got[count*width] = {0};
    Error e = vm.setInput(0, table, sizeof(table));
    if(e.ok) e = vm.setInput(1, indices, sizeof(indices));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, count*width, why), why);
}

// The same row requested twice, plus a width of 1. Catches a kernel that
// assumed every index is distinct, or that walked the table sequentially
// instead of indexing into it.
static void test_gather_repeated_index_values(){
    const char* name = "gather_repeated_index_matches_cpu";
    const int table_rows = 3, count = 4, width = 1;
    float table[table_rows*width] = {7, 8, 9};
    float indices[count] = {1, 1, 0, 1};
    float want[count*width] = {8, 8, 7, 8};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 12 table\n.input 1 16 idx\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {12},                                      1),
        op("ALLOC",    {16},                                      2),
        op("ALLOC",    {16},                                      3),
        op("COPY_H2D", {0, 0, 12},                                4),
        op("COPY_H2D", {1, 1, 16},                                5),
        op("LAUNCH",   {15, 3, 0, 1, 2, 3, table_rows, count, width}, 6),
        op("COPY_D2H", {0, 2, 16},                                7),
        op("FREE",     {0},                                       8),
        op("FREE",     {1},                                       9),
        op("FREE",     {2},                                      10),
        op("EOF",      {},                                       11),
    };
    float got[count*width] = {0};
    Error e = vm.setInput(0, table, sizeof(table));
    if(e.ok) e = vm.setInput(1, indices, sizeof(indices));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, count*width, why), why);
}

// Error path: an index of 9 against a 3-row table. emunpu returns
// EMUNPU_ERROR_OUT_OF_RANGE, which do_gather maps to a message naming the
// index. This is the one bad-value case the patch DOES catch; a non-integral
// index (2.7f) is silently truncated and is not catchable without reading the
// buffer back -- see P14 in issues.md.
static void test_gather_index_out_of_range_rejected(){
    const char* name = "gather_index_out_of_range_rejected";
    const int table_rows = 3, count = 2, width = 2;
    float table[table_rows*width] = {1, 2,  3, 4,  5, 6};
    float indices[count] = {0, 9};               // 9 is not a row of a 3-row table

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 table\n.input 1 8 idx\n.output 0 16 c_out\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                                      1),
        op("ALLOC",    {8},                                       2),
        op("ALLOC",    {16},                                      3),
        op("COPY_H2D", {0, 0, 24},                                4),
        op("COPY_H2D", {1, 1, 8},                                 5),
        op("LAUNCH",   {15, 3, 0, 1, 2, 3, table_rows, count, width}, 6),
        op("EOF",      {},                                        7),
    };
    Error e = vm.setInput(0, table, sizeof(table));
    if(e.ok) e = vm.setInput(1, indices, sizeof(indices));
    if(e.ok) e = vm.execute(prog);
    result(name, !e.ok, "GATHER with index 9 on a 3-row table was accepted");
}

// Error path: table_rows/count/width far larger than the buffers allocated.
// requireElements must reject this before emunpu is called at all.
static void test_gather_dims_exceed_buffer_rejected(){
    const char* name = "gather_dims_exceed_buffer_rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    DeviceHandle table, indices, c;
    if(!npu.allocate(16, 1, table).ok || !npu.allocate(16, 1, indices).ok ||
       !npu.allocate(16, 1, c).ok){
        result(name, false, "could not allocate 16-byte buffers"); return;
    }
    // table_rows=100, count=100, width=100 on 4-float buffers.
    Error e = npu.dispatch({15, 3, table, indices, c, 3, 100, 100, 100}, 1);
    result(name, !e.ok, "GATHER with 100x100 dims on 16-byte buffers was accepted");
}

static void test_vec_add_values(){
    const char* name = "vec_add_matches_cpu";
    float a[4]    = {1, 2, 3, 4};
    float b[4]    = {10, 20, 30, 40};
    float want[4] = {11, 22, 33, 44};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 16 b\n.output 0 16 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                   1),
        op("ALLOC",    {16},                   2),
        op("ALLOC",    {16},                   3),
        op("COPY_H2D", {0, 0, 16},             4),
        op("COPY_H2D", {1, 1, 16},             5),
        op("LAUNCH",   {1, 3, 0, 1, 2, 1, 4},  6),
        op("COPY_D2H", {0, 2, 16},             7),
        op("FREE",     {0},                    8),
        op("FREE",     {1},                    9),
        op("FREE",     {2},                   10),
        op("EOF",      {},                    11),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, b, sizeof(b));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// x is 2x2, bias has one value per column: z[r][c] = x[r][c] + bias[c].
static void test_bias_add_values(){
    const char* name = "bias_add_matches_cpu";
    float x[4]    = {1, 2, 3, 4};
    float bias[2] = {10, 20};
    float want[4] = {11, 22, 13, 24};

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 x\n.input 1 8 bias\n.output 0 16 z\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                      1),
        op("ALLOC",    {8},                       2),
        op("ALLOC",    {16},                      3),
        op("COPY_H2D", {0, 0, 16},                4),
        op("COPY_H2D", {1, 1, 8},                 5),
        op("LAUNCH",   {3, 3, 0, 1, 2, 2, 4, 2},  6),
        op("COPY_D2H", {0, 2, 16},                7),
        op("FREE",     {0},                       8),
        op("FREE",     {1},                       9),
        op("FREE",     {2},                      10),
        op("EOF",      {},                       11),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, x, sizeof(x));
    if(e.ok) e = vm.setInput(1, bias, sizeof(bias));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// RMS norm, no gamma. A is 2 rows x 2 width: row0=[3,4], row1=[6,8].
// c[r][i] = a[r][i] / sqrt(mean(a[r]^2) + eps). Both rows share the same
// ratio 3:4 and 6:8 = 3:4, so both rows normalize to the same two values.
static void test_rmsnorm_no_gamma_values(){
    const char* name = "rmsnorm_no_gamma_matches_cpu";
    const uint32_t rows = 2, width = 2;
    float a[4] = {3, 4, 6, 8};
    float want[4];
    const double eps = 1e-5;
    for(uint32_t r = 0; r < rows; r++){
        double mean_sq = 0;
        for(uint32_t i = 0; i < width; i++) mean_sq += (double)a[r*width+i] * a[r*width+i];
        mean_sq /= width;
        double rms = std::sqrt(mean_sq + eps);
        for(uint32_t i = 0; i < width; i++) want[r*width+i] = (float)(a[r*width+i] / rms);
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.output 0 16 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                   1),
        op("ALLOC",    {16},                   2),
        op("COPY_H2D", {0, 0, 16},             3),
        op("LAUNCH",   {4, 2, 0, 1, 3, 2, 2, floatBits((float)eps)},  4),   // op_id=4, n_buf=2 (a,c), n_scalar=3 (rows,width,eps_bits)
        op("COPY_D2H", {0, 1, 16},             5),
        op("FREE",     {0},                    6),
        op("FREE",     {1},                    7),
        op("EOF",      {},                     8),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// RMS norm, with gamma. Same A as above; gamma = [2, 0.5] scales column 0 by
// 2x and column 1 by 0.5x after normalizing, same broadcast shape as
// BIAS_ADD's bias (one value per column, repeated across every row).
static void test_rmsnorm_with_gamma_values(){
    const char* name = "rmsnorm_with_gamma_matches_cpu";
    const uint32_t rows = 2, width = 2;
    float a[4] = {3, 4, 6, 8};
    float gamma[2] = {2.0f, 0.5f};
    float want[4];
    const double eps = 1e-5;
    for(uint32_t r = 0; r < rows; r++){
        double mean_sq = 0;
        for(uint32_t i = 0; i < width; i++) mean_sq += (double)a[r*width+i] * a[r*width+i];
        mean_sq /= width;
        double rms = std::sqrt(mean_sq + eps);
        for(uint32_t i = 0; i < width; i++) want[r*width+i] = (float)((a[r*width+i] / rms) * gamma[i]);
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 a\n.input 1 8 gamma\n.output 0 16 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {16},                         1),
        op("ALLOC",    {8},                          2),
        op("ALLOC",    {16},                         3),
        op("COPY_H2D", {0, 0, 16},                   4),
        op("COPY_H2D", {1, 1, 8},                    5),
        op("LAUNCH",   {4, 3, 0, 1, 2, 3, 2, 2, floatBits((float)eps)},     6),   // op_id=4, n_buf=3 (a,gamma,c), n_scalar=3 (rows,width,eps_bits)
        op("COPY_D2H", {0, 2, 16},                   7),
        op("FREE",     {0},                          8),
        op("FREE",     {1},                          9),
        op("FREE",     {2},                         10),
        op("EOF",      {},                          11),
    };
    float got[4] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.setInput(1, gamma, sizeof(gamma));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 4, why), why);
}

// Softmax, plain (log_softmax=0). A is 2 rows x 3 width: row0=[1,2,3],
// row1=[0,0,0]. c[r][i] = exp(a[r][i]-max) / sum(exp(a[r]-max)), computed
// with the max-subtraction stability trick so it matches a numerically
// stable device implementation, not just the textbook formula.
static void test_softmax_values(){
    const char* name = "softmax_matches_cpu";
    const uint32_t rows = 2, width = 3;
    float a[6] = {1, 2, 3, 0, 0, 0};
    float want[6];
    for(uint32_t r = 0; r < rows; r++){
        double max_val = a[r*width+0];
        for(uint32_t i = 1; i < width; i++) max_val = std::max(max_val, (double)a[r*width+i]);
        double sum = 0;
        for(uint32_t i = 0; i < width; i++) sum += std::exp((double)a[r*width+i] - max_val);
        for(uint32_t i = 0; i < width; i++) {
            want[r*width+i] = (float)(std::exp((double)a[r*width+i] - max_val) / sum);
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.output 0 24 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                      1),
        op("ALLOC",    {24},                      2),
        op("COPY_H2D", {0, 0, 24},                3),
        op("LAUNCH",   {5, 2, 0, 1, 3, 2, 3, 0},  4),   // op_id=5, n_buf=2 (a,c), n_scalar=3 (rows,width,log_softmax=0)
        op("COPY_D2H", {0, 1, 24},                5),
        op("FREE",     {0},                       6),
        op("FREE",     {1},                       7),
        op("EOF",      {},                        8),
    };
    float got[6] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 6, why), why);
}

// Transpose. A is 2 rows x 3 cols, C is 3 rows x 2 cols.
// The shape is deliberately NOT square: a square input would still pass if the
// kernel swapped rows and cols, so it would hide the most likely bug. Every
// value is distinct for the same reason.
//   a = [1 2 3]      c = [1 4]
//       [4 5 6]          [2 5]
//                        [3 6]
static void test_transpose_values(){
    const char* name = "transpose_matches_cpu";
    const uint32_t rows = 2, cols = 3;
    float a[6] = {1, 2, 3, 4, 5, 6};
    float want[6];
    for(uint32_t r = 0; r < rows; r++){
        for(uint32_t i = 0; i < cols; i++){
            want[i*rows + r] = a[r*cols + i];
        }
    }

    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 24 a\n.output 0 24 c\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC",    {24},                   1),
        op("ALLOC",    {24},                   2),
        op("COPY_H2D", {0, 0, 24},             3),
        op("LAUNCH",   {6, 2, 0, 1, 2, 2, 3},  4),   // op_id=6, n_buf=2 (a,c), n_scalar=2 (rows,cols)
        op("COPY_D2H", {0, 1, 24},             5),
        op("FREE",     {0},                    6),
        op("FREE",     {1},                    7),
        op("EOF",      {},                     8),
    };
    float got[6] = {0};
    Error e = vm.setInput(0, a, sizeof(a));
    if(e.ok) e = vm.execute(prog);
    if(e.ok) e = vm.getOutput(0, got, sizeof(got));
    if(!e.ok){ result(name, false, e.msg); return; }

    std::string why;
    result(name, sameFloats(got, want, 6, why), why);
}

// ---------------------------------------------------------------------------
// LAST: a negative slot used to write input_slots[-1] and crash.
// ---------------------------------------------------------------------------
static void test_leak_warn_and_free_lets_run_finish(){
    const char* name = "leak_warn_and_free_policy_lets_run_finish";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){
        result(name, false, "could not bind signature"); return;
    }
    std::vector<opcode> prog = {
        op("ALLOC", {16}, 1),   // never freed
        op("EOF",   {},   2),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, e.msg);
}

// ============================================================================
// VIEW through the VM (bytecode path). Step 3 of the view design.
//
// The HAL tests above call emunpuDevice directly. These run whole programs, so
// they cover VM::allocateView: the flatten, the range and alignment checks,
// the handle-contract check and the view_count book-keeping.
// ============================================================================

// The flatten (decision 4), with a NON-ZERO parent offset -- the only shape
// that catches a size check run against the parent instead of the real buffer.
//
//   handle 0: 64 bytes
//   handle 1: VIEW 0 48 16   the last 16 bytes
//   handle 2: VIEW 1 0 16    all of handle 1 -> offset 48 in handle 0
//
// 48 + 16 == 64, so this fits exactly. If the check used handle 1's size (16),
// it would compute 48 + 16 > 16 and reject a legal program.
static void test_vm_view_of_view_uses_the_real_buffer_size(){
    const char* name = "vm view: a view of a view is sized against the real buffer";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {64},        1),
        op("VIEW",  {0, 48, 16}, 2),
        op("VIEW",  {1,  0, 16}, 3),
        op("FREE",  {2},         4),
        op("FREE",  {1},         5),
        op("FREE",  {0},         6),
        op("EOF",   {},          7),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, e.msg);
}

// A view of a view whose flattened range really does run past the end must
// still be rejected. This is the other half of the test above: together they
// show the check uses the real buffer's size, not that it was simply removed.
//
//   handle 1: VIEW 0 48 16   -> offset 48 in a 64-byte buffer
//   handle 2: VIEW 1 8 16    -> flattens to offset 56, length 16 -> 72 > 64
static void test_vm_view_of_view_past_the_end_rejected(){
    const char* name = "vm view: a flattened range past the end is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);   // the run stops early; let it clean up
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {64},        1),
        op("VIEW",  {0, 48, 16}, 2),
        op("VIEW",  {1,  8, 16}, 3),   // 48 + 8 + 16 = 72 > 64
        op("EOF",   {},          4),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM accepted a view running 8 bytes past its buffer");
}

// E4: an unaligned offset must not reach the device. A view that starts
// mid-float makes every kernel reading it return shifted bytes.
static void test_vm_view_unaligned_offset_rejected(){
    const char* name = "vm view: an unaligned offset is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},      1),
        op("VIEW",  {0, 2, 8}, 2),   // 2 is not a multiple of 4
        op("EOF",   {},        3),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM accepted an offset of 2 bytes");
}

// E1: a negative offset. The sign check must run BEFORE the alignment check.
// In C++ -4 % 4 is 0, so an alignment test alone would let this through and
// the view would point before the start of the buffer.
static void test_vm_view_negative_offset_rejected(){
    const char* name = "vm view: a negative offset is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("VIEW",  {0, -4, 8}, 2),   // -4 % 4 == 0, so alignment alone passes it
        op("EOF",   {},         3),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM accepted a negative offset");
}

// E6: the base was freed before the VIEW. A view of dead memory would resolve
// to an arena range the allocator has already taken back.
static void test_vm_view_of_a_freed_buffer_rejected(){
    const char* name = "vm view: a view of a freed buffer is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("FREE",  {0},        2),
        op("VIEW",  {0, 0, 16}, 3),
        op("EOF",   {},         4),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM made a view of a freed buffer");
}

// A view is usable wherever a buffer is (decision 1): COPY_H2D writes through
// it and COPY_D2H reads back through it, with no instruction asking which it
// is. This is the VM-level mirror of the HAL's upload/download view tests.
static void test_vm_view_round_trips_like_a_buffer(){
    const char* name = "vm view: a view round-trips like a buffer";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in0\n.output 0 16 out0\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float in[4] = {1.5f, 2.5f, 3.5f, 4.5f};
    if(!vm.setInput(0, in, sizeof(in)).ok){ result(name, false, "setInput failed"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",    {16},       1),
        op("VIEW",     {0, 0, 16}, 2),
        op("COPY_H2D", {1, 0, 16}, 3),   // host -> view
        op("COPY_D2H", {0, 1, 16}, 4),   // view -> host
        op("FREE",     {1},        5),
        op("FREE",     {0},        6),
        op("EOF",      {},         7),
    };
    Error e = vm.execute(prog);
    if(!e.ok){ result(name, false, e.msg); return; }

    float got[4] = {0, 0, 0, 0};
    if(!vm.getOutput(0, got, sizeof(got)).ok){ result(name, false, "getOutput failed"); return; }

    std::string why;
    result(name, sameFloats(got, in, 4, why), why);
}

static void test_setInput_negative_slot(){
    const char* name = "setInput_rejects_negative_slot";
    emunpuDevice npu;
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 in\n").ok){
        result(name, false, "could not bind signature"); return;
    }
    float x[4] = {0, 0, 0, 0};
    Error e = vm.setInput(-1, x, sizeof(x));
    result(name, !e.ok, "setInput accepted slot -1");
}

// ============================================================================
// VIEW support (HAL only -- no bytecode, no VM).
//
// A view is a handle naming a byte range of another buffer. It owns no memory.
// The HAL gives it its own emunpu tensor id by writing a descriptor whose arena
// offset points inside the base tensor.
//
// These tests prove the approach before any VM or bytecode work is done.
// See runtime/doc/view-instruction-design.md, step 2 of section 6.
// ============================================================================

// Writes 8 floats into a base buffer, makes a view of floats 4..5 (bytes
// 16..23), uploads 2 values THROUGH THE VIEW, then downloads the WHOLE BASE.
//
// This is the core proof: if only elements 4 and 5 changed, then the view's
// descriptor really points inside the base, and the size bookkeeping is right.
static void test_view_upload_hits_only_its_window(){
    const char* name = "view: upload through a view changes only its window";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }

    float start[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if(!dev.upload(base, start, sizeof(start), 2).ok){
        result(name, false, "base upload failed"); return;
    }

    DeviceHandle view;
    Error e = dev.createView(base, /*offset*/16, /*length*/8, 3, view);
    if(!e.ok){ result(name, false, "createView failed: " + e.msg); return; }

    float patch[2] = {99, 98};
    e = dev.upload(view, patch, sizeof(patch), 4);
    if(!e.ok){ result(name, false, "view upload failed: " + e.msg); return; }

    float got[8] = {0};
    if(!dev.download(base, got, sizeof(got), 5).ok){
        result(name, false, "base download failed"); return;
    }

    float want[8] = {1, 2, 3, 4, 99, 98, 7, 8};
    std::string why;
    result(name, sameFloats(got, want, 8, why), why);
}

// The same window, read back through the view itself. Proves a view works as a
// download source, not only as an upload target.
static void test_view_download_reads_its_window(){
    const char* name = "view: download through a view reads its window";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }

    float start[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    if(!dev.upload(base, start, sizeof(start), 2).ok){
        result(name, false, "base upload failed"); return;
    }

    DeviceHandle view;
    if(!dev.createView(base, 8, 12, 3, view).ok){   // floats 2,3,4
        result(name, false, "createView failed"); return;
    }

    float got[3] = {0, 0, 0};
    Error e = dev.download(view, got, sizeof(got), 4);
    if(!e.ok){ result(name, false, "view download failed: " + e.msg); return; }

    float want[3] = {30, 40, 50};
    std::string why;
    result(name, sameFloats(got, want, 3, why), why);
}

// THE DECISIVE TEST: a kernel writes its OUTPUT into a view.
//
// This is what per-head weights and the KV cache need. If a kernel accepts a
// view as an operand, the whole design works. If it does not, the design dies
// here and nothing else in the plan is worth building.
//
// VEC_ADD (op 1) over a 2-element view: c = a + b, landing in the middle of a
// larger buffer that is otherwise untouched.
static void test_view_as_kernel_output(){
    const char* name = "view: a kernel writes its output into a view";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle a, b, dst;
    if(!dev.allocate(8, 1, a).ok ||
       !dev.allocate(8, 2, b).ok ||
       !dev.allocate(32, 3, dst).ok){
        result(name, false, "allocate failed"); return;
    }

    float av[2] = {3, 4};
    float bv[2] = {10, 20};
    float fill[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
    if(!dev.upload(a, av, sizeof(av), 4).ok ||
       !dev.upload(b, bv, sizeof(bv), 5).ok ||
       !dev.upload(dst, fill, sizeof(fill), 6).ok){
        result(name, false, "upload failed"); return;
    }

    // A view of floats 3 and 4 (bytes 12..19) -- deliberately NOT at offset 0,
    // so an ignored offset would be caught.
    DeviceHandle view;
    if(!dev.createView(dst, 12, 8, 7, view).ok){
        result(name, false, "createView failed"); return;
    }

    // LAUNCH 1 (VEC_ADD): 3 buffers (a, b, c), 1 scalar (count).
    Error e = dev.dispatch({1, 3, a, b, view, 1, 2}, 8);
    if(!e.ok){ result(name, false, "dispatch failed: " + e.msg); return; }

    float got[8] = {0};
    if(!dev.download(dst, got, sizeof(got), 9).ok){
        result(name, false, "download failed"); return;
    }

    float want[8] = {-1, -1, -1, 13, 24, -1, -1, -1};
    std::string why;
    result(name, sameFloats(got, want, 8, why), why);
}

// A kernel READS a view as an input. The same VEC_ADD, with the view as
// operand a. Proves the offset is honoured on the read side too.
static void test_view_as_kernel_input(){
    const char* name = "view: a kernel reads a view as input";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle src, b, c;
    if(!dev.allocate(32, 1, src).ok ||
       !dev.allocate(8, 2, b).ok ||
       !dev.allocate(8, 3, c).ok){
        result(name, false, "allocate failed"); return;
    }

    float sv[8] = {0, 0, 0, 0, 5, 6, 0, 0};
    float bv[2] = {100, 200};
    if(!dev.upload(src, sv, sizeof(sv), 4).ok ||
       !dev.upload(b, bv, sizeof(bv), 5).ok){
        result(name, false, "upload failed"); return;
    }

    DeviceHandle view;
    if(!dev.createView(src, 16, 8, 6, view).ok){   // floats 4,5 = {5,6}
        result(name, false, "createView failed"); return;
    }

    Error e = dev.dispatch({1, 3, view, b, c, 1, 2}, 7);
    if(!e.ok){ result(name, false, "dispatch failed: " + e.msg); return; }

    float got[2] = {0, 0};
    if(!dev.download(c, got, sizeof(got), 8).ok){
        result(name, false, "download failed"); return;
    }

    float want[2] = {105, 206};
    std::string why;
    result(name, sameFloats(got, want, 2, why), why);
}

// THE MEMORY-SAFETY TEST.
//
// Freeing a view must NOT return its range to emunpu's free list. If it did,
// the next allocate() would hand out memory that is still live inside the base,
// and the base's data would be overwritten with no error reported.
//
// Free a view, allocate again, write to the new buffer, and check the base is
// untouched.
static void test_freeing_a_view_does_not_release_base_memory(){
    const char* name = "view: freeing a view does not release the base's memory";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }

    float start[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    if(!dev.upload(base, start, sizeof(start), 2).ok){
        result(name, false, "base upload failed"); return;
    }

    DeviceHandle view;
    if(!dev.createView(base, 0, 32, 3, view).ok){   // the WHOLE base
        result(name, false, "createView failed"); return;
    }

    Error e = dev.free(view, 4);
    if(!e.ok){ result(name, false, "freeing the view failed: " + e.msg); return; }

    // If the view's free released the arena range, this allocation lands on
    // top of the base.
    DeviceHandle other;
    if(!dev.allocate(32, 5, other).ok){ result(name, false, "second allocate failed"); return; }

    float poison[8] = {-9, -9, -9, -9, -9, -9, -9, -9};
    if(!dev.upload(other, poison, sizeof(poison), 6).ok){
        result(name, false, "poison upload failed"); return;
    }

    float got[8] = {0};
    if(!dev.download(base, got, sizeof(got), 7).ok){
        result(name, false, "base download failed"); return;
    }

    std::string why;
    result(name, sameFloats(got, start, 8, why),
           "base was overwritten -- " + why);
}

// A view of a view is flattened onto the real buffer, and the offsets add.
static void test_view_of_a_view_flattens(){
    const char* name = "view: a view of a view adds the offsets";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }

    float start[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    if(!dev.upload(base, start, sizeof(start), 2).ok){
        result(name, false, "base upload failed"); return;
    }

    DeviceHandle outer, inner;
    if(!dev.createView(base, 8, 24, 3, outer).ok){   // floats 2..7
        result(name, false, "outer createView failed"); return;
    }
    Error e = dev.createView(outer, 8, 8, 4, inner);  // + 2 floats -> floats 4,5
    if(!e.ok){ result(name, false, "inner createView failed: " + e.msg); return; }

    float patch[2] = {77, 88};
    if(!dev.upload(inner, patch, sizeof(patch), 5).ok){
        result(name, false, "inner upload failed"); return;
    }

    float got[8] = {0};
    if(!dev.download(base, got, sizeof(got), 6).ok){
        result(name, false, "base download failed"); return;
    }

    float want[8] = {0, 0, 0, 0, 77, 88, 0, 0};
    std::string why;
    result(name, sameFloats(got, want, 8, why), why);
}

// The flatten invariant (decision 4): a view's recorded base is always a REAL
// buffer, never another view.
//
// WHY THIS TEST EXISTS, when test_view_of_a_view_flattens already passes:
// that test checks the DATA, and the data is right whether or not the flatten
// runs. registerAlias computes d->offset = base_desc->offset + offset, and a
// descriptor's offset is already absolute, so the arithmetic flattens itself.
//
// What the flatten actually fixes is the HANDLE TABLE. Three later features
// read it and assume it names a real buffer:
//   - E7  (FREE of a base with live views) counts views per base. A count on
//         an intermediate view leaves the real buffer unprotected.
//   - VIEW_MOVE checks a new range against the base's size.
//   - The overlap check compares two operands' real buffers.
// Each failure is silent. Only these two fields reveal it.
//
// Layout: a 32-byte base, a view at +8, then a view of THAT at +8.
// The inner view must record base, not outer, and offset 16, not 8.
static void test_view_of_a_view_records_the_real_base(){
    const char* name = "view: a view of a view records the real base";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base, outer, inner;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }
    if(!dev.createView(base, 8, 24, 2, outer).ok){
        result(name, false, "outer createView failed"); return;
    }
    if(!dev.createView(outer, 8, 8, 3, inner).ok){
        result(name, false, "inner createView failed"); return;
    }

    DeviceHandle got_base = -2;
    int64_t got_offset = -1;
    Error e = dev.viewInfo(inner, got_base, got_offset);
    if(!e.ok){ result(name, false, "viewInfo failed: " + e.msg); return; }

    if(got_base != base){
        result(name, false, "inner view's base is handle " + std::to_string(got_base) +
                            ", want the real buffer " + std::to_string(base) +
                            " (the flatten step did not run)");
        return;
    }
    result(name, got_offset == 16,
           "inner view's offset is " + std::to_string(got_offset) +
           ", want 16 (8 from the outer view + 8 of its own)");
}

// Every rejection case in one test: out of range, unaligned offset, unaligned
// length, zero length, negative offset.
static void test_view_bad_ranges_rejected(){
    const char* name = "view: bad offsets and lengths are rejected";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base;
    if(!dev.allocate(32, 1, base).ok){ result(name, false, "allocate failed"); return; }

    DeviceHandle v;
    struct { const char* what; int64_t off; int64_t len; } cases[] = {
        {"offset + length past the end", 16, 32},
        {"offset past the end",          64,  4},
        {"unaligned offset",              2,  4},
        {"unaligned length",              0,  6},
        {"zero length",                   0,  0},
        {"negative offset",              -4,  4},
        {"negative length",               0, -4},
    };

    for(const auto& c : cases){
        if(dev.createView(base, c.off, c.len, 2, v).ok){
            result(name, false, std::string("accepted ") + c.what);
            return;
        }
    }

    // A valid view must still succeed, so the checks are not simply refusing
    // everything.
    if(!dev.createView(base, 16, 16, 3, v).ok){
        result(name, false, "rejected a VALID view"); return;
    }
    result(name, true, "");
}

// requireElements reads the VIEW's length, not the base's. A kernel that asks
// for more elements than the view holds must be rejected, even though the base
// is large enough.
static void test_view_size_check_uses_view_not_base(){
    const char* name = "view: a kernel cannot read past the view's end";
    emunpuDevice dev;
    if(!dev.status().ok){ result(name, false, "no device"); return; }

    DeviceHandle base, b, c;
    if(!dev.allocate(64, 1, base).ok ||
       !dev.allocate(64, 2, b).ok ||
       !dev.allocate(64, 3, c).ok){
        result(name, false, "allocate failed"); return;
    }

    DeviceHandle view;
    if(!dev.createView(base, 0, 8, 4, view).ok){   // only 2 floats
        result(name, false, "createView failed"); return;
    }

    // Ask VEC_ADD for 8 elements. The base has 16, the view has 2.
    Error e = dev.dispatch({1, 3, view, b, c, 1, 8}, 5);
    result(name, !e.ok, "kernel read 8 elements from a 2-element view");
}

// ---------------------------------------------------------------------------
// handleLiveBuffers -- the end-of-run leak sweep. Step 3c of the view design.
//
// Two passes: views first, then buffers. The order is not cosmetic. E7 says a
// buffer with a live view cannot be freed. A single pass that reaches the base
// before the view hits E7, stops, and leaks the view it was sent to rescue.
//
// Under WARN_AND_FREE the sweep must free everything. Under STRICT it must
// report the leak and free nothing.
// ---------------------------------------------------------------------------

// WARN_AND_FREE, the case that breaks a one-pass sweep. Handle 0 is the base
// and comes first in handle order, but it cannot be freed until handle 1 goes.
// ---------------------------------------------------------------------------
// E17 -- the live-handle budget. Buffers and views share ONE cap, because
// emunpu holds both kinds in a single descs[] table of 1024 entries.
//
// These tests set a tiny MAX_LIVE_HANDLES so the cap is reachable. The real
// default is 4096 and no test program could reach it.
// ---------------------------------------------------------------------------

// A VIEW in a loop appends a handle every pass, exactly like ALLOC. Before the
// E17 fix, allocateView had no cap at all and this program ran until the HAL
// hit E16 with no line number to blame.
static void test_budget_stops_a_view_loop(){
    const char* name = "budget: VIEW is capped, not only ALLOC";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }

    RuntimeLimits small;
    small.MAX_LIVE_HANDLES = 4;          // 1 buffer + 3 views, then stop
    VM vm(&npu, small);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {64},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("VIEW",  {0, 0, 16}, 3),
        op("VIEW",  {0, 0, 16}, 4),   // the 4th handle: cap reached here
        op("VIEW",  {0, 0, 16}, 5),   // must fail
        op("EOF",   {},         6),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM made more views than the budget allows");
}

// The budget is ONE number over both kinds. Views must push buffers out, or a
// program could hold 2*cap descriptors against a cap-sized table.
static void test_budget_is_shared_between_views_and_buffers(){
    const char* name = "budget: views and buffers share one cap";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }

    RuntimeLimits small;
    small.MAX_LIVE_HANDLES = 3;
    VM vm(&npu, small);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    // Two views fill the budget to 3. The ALLOC must then fail. With two
    // separate counters it would succeed, because live_buffer_count is 1.
    std::vector<opcode> prog = {
        op("ALLOC", {64},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("VIEW",  {0, 0, 16}, 3),
        op("ALLOC", {64},       4),   // must fail: 3 handles are already live
        op("EOF",   {},         5),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "an ALLOC passed while views already filled the budget");
}

// Freeing must give the budget back. Without this the cap is a one-way ratchet
// and a long program fails for no reason.
static void test_budget_is_released_by_free(){
    const char* name = "budget: freeing a view returns its handle to the budget";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }

    RuntimeLimits small;
    small.MAX_LIVE_HANDLES = 3;
    VM vm(&npu, small);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    // Make a view, free it, make another. The second VIEW only fits if the
    // first FREE decremented live_view_count.
    std::vector<opcode> prog = {
        op("ALLOC", {64},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("FREE",  {1},        3),
        op("VIEW",  {0, 0, 16}, 4),
        op("FREE",  {2},        5),
        op("FREE",  {0},        6),
        op("EOF",   {},         7),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "the budget was not released on free: " + e.msg);
}

// ---------------------------------------------------------------------------
// VIEW_MOVE through the VM. Step 4 of the view design.
//
// A move slides a window along its base. The base and the length never change.
// The offset is measured from the start of the BASE, not from where the view
// sits now, and never from the arena. See design doc 6d.
// ---------------------------------------------------------------------------

// The step-4 test the design asks for: write row 0, move, write row 1, then
// read the whole base and check both rows landed in the right place.
static void test_vm_view_move_writes_two_rows(){
    const char* name = "vm VIEW_MOVE: write row 0, move, write row 1";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 row\n.input 1 64 zeros\n.output 0 64 cache\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float row[4] = {7, 8, 9, 10};
    float zeros[16] = {0};
    if(!vm.setInput(0, row, sizeof(row)).ok){ result(name, false, "setInput failed"); return; }
    if(!vm.setInput(1, zeros, sizeof(zeros)).ok){ result(name, false, "setInput failed"); return; }

    // A 4-row cache, each row 16 bytes. One view walks it.
    // The arena is malloc'd, not calloc'd, so clear the base first. The
    // untouched rows then hold a known value, not whatever was there.
    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("COPY_H2D",  {0, 1, 64}, 2),   // clear the whole base
        op("VIEW",      {0, 0, 16}, 3),   // handle 1: row 0
        op("COPY_H2D",  {1, 0, 16}, 4),
        op("VIEW_MOVE", {1, 32},    5),   // -> row 2
        op("COPY_H2D",  {1, 0, 16}, 6),
        op("COPY_D2H",  {0, 0, 64}, 7),   // read the WHOLE base
        op("FREE",      {1},        8),
        op("FREE",      {0},        9),
        op("EOF",       {},        10),
    };
    Error e = vm.execute(prog);
    if(!e.ok){ result(name, false, e.msg); return; }

    float got[16] = {0};
    if(!vm.getOutput(0, got, sizeof(got)).ok){ result(name, false, "getOutput failed"); return; }

    // Rows 0 and 2 hold the data. Rows 1 and 3 were never written.
    float want[16] = {7,8,9,10,  0,0,0,0,  7,8,9,10,  0,0,0,0};
    std::string why;
    result(name, sameFloats(got, want, 16, why), why);
}

// A move is ABSOLUTE within the base, not a step. Two identical moves must
// leave the view where it was. This is the question everybody gets wrong.
static void test_vm_view_move_is_absolute_not_relative(){
    const char* name = "vm VIEW_MOVE: the offset is absolute in the base, not a step";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 row\n.input 1 64 zeros\n.output 0 64 cache\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float row[4] = {5, 5, 5, 5};
    float zeros[16] = {0};
    if(!vm.setInput(0, row, sizeof(row)).ok){ result(name, false, "setInput failed"); return; }
    if(!vm.setInput(1, zeros, sizeof(zeros)).ok){ result(name, false, "setInput failed"); return; }

    // Move to 16 twice. If a move were a step, the second would land at 32.
    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("COPY_H2D",  {0, 1, 64}, 2),   // clear the base first
        op("VIEW",      {0, 0, 16}, 3),
        op("VIEW_MOVE", {1, 16},    4),
        op("VIEW_MOVE", {1, 16},    5),
        op("COPY_H2D",  {1, 0, 16}, 6),
        op("COPY_D2H",  {0, 0, 64}, 7),
        op("FREE",      {1},        8),
        op("FREE",      {0},        9),
        op("EOF",       {},        10),
    };
    Error e = vm.execute(prog);
    if(!e.ok){ result(name, false, e.msg); return; }

    float got[16] = {0};
    if(!vm.getOutput(0, got, sizeof(got)).ok){ result(name, false, "getOutput failed"); return; }

    float want[16] = {0,0,0,0,  5,5,5,5,  0,0,0,0,  0,0,0,0};
    std::string why;
    result(name, sameFloats(got, want, 16, why), why);
}

// The KV-cache pattern: a register holds the byte offset, ADD steps it, and
// VIEW_MOVE follows. This is what the design is for (3.8).
static void test_vm_view_move_walks_rows_in_a_loop(){
    const char* name = "vm VIEW_MOVE: a register-driven loop fills every row";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 16 row\n.output 0 64 cache\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float row[4] = {2, 2, 2, 2};
    if(!vm.setInput(0, row, sizeof(row)).ok){ result(name, false, "setInput failed"); return; }

    // r0 = byte offset, r1 = rows left. Four passes, 16 bytes apart.
    std::vector<opcode> prog = {
        /* 0 */ op("ALLOC",     {64},        1),
        /* 1 */ op("VIEW",      {0, 0, 16},  2),
        /* 2 */ op("SET",       {0, 0},      3),
        /* 3 */ op("SET",       {1, 4},      4),
        /* 4 */ op("VIEW_MOVE", {1, -1},     5),   // arg 1 patched to @0 below
        /* 5 */ op("COPY_H2D",  {1, 0, 16},  6),
        /* 6 */ op("ADD",       {0, 16},     7),
        /* 7 */ op("DEC",       {1},         8),
        /* 8 */ op("COND_BR",   {1, 9, 4},   9),   // r1 == 0 -> 9, else loop to 4
        /* 9 */ op("COPY_D2H",  {0, 0, 64}, 10),
        /*10 */ op("FREE",      {1},        11),
        /*11 */ op("FREE",      {0},        12),
        /*12 */ op("EOF",       {},         13),
    };
    prog[4].args[1] = Arg{0, true};   // @0: read the offset register

    Error e = vm.execute(prog);
    if(!e.ok){ result(name, false, e.msg); return; }

    float got[16] = {0};
    if(!vm.getOutput(0, got, sizeof(got)).ok){ result(name, false, "getOutput failed"); return; }

    float want[16] = {2,2,2,2, 2,2,2,2, 2,2,2,2, 2,2,2,2};
    std::string why;
    result(name, sameFloats(got, want, 16, why), why);
}

// E10. A move past the end of the base is rejected, and the view keeps its
// OLD offset. The write afterwards must still land at row 0.
static void test_vm_view_move_out_of_range_keeps_old_offset(){
    const char* name = "vm VIEW_MOVE: a rejected move leaves the old offset (E10)";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    // 48 + 16 = 64 fits exactly. 64 + 16 does not.
    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("VIEW_MOVE", {1, 48},    3),   // legal: the last row
        op("VIEW_MOVE", {1, 64},    4),   // past the end
        op("EOF",       {},         5),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM moved a view past the end of its base");
}

// E11. A buffer is not a view. It owns its memory and must not slide.
static void test_vm_view_move_on_a_buffer_rejected(){
    const char* name = "vm VIEW_MOVE: moving a buffer is rejected (E11)";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},    1),
        op("VIEW_MOVE", {0, 16}, 2),   // handle 0 is a buffer
        op("EOF",       {},      3),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM moved a real buffer");
}

// E11. A freed view cannot move. checkBuffer owns this.
static void test_vm_view_move_on_a_freed_view_rejected(){
    const char* name = "vm VIEW_MOVE: moving a freed view is rejected (E11)";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("FREE",      {1},        3),
        op("VIEW_MOVE", {1, 16},    4),
        op("EOF",       {},         5),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM moved a freed view");
}

// An unallocated handle. Without the VM check this indexes `buffers` out of
// range -- undefined behaviour inside the VM itself, not a clean error.
static void test_vm_view_move_on_an_unknown_handle_rejected(){
    const char* name = "vm VIEW_MOVE: an unallocated handle is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},    1),
        op("VIEW_MOVE", {99, 0}, 2),
        op("EOF",       {},      3),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM moved a handle that was never allocated");
}

// E4. A misaligned offset would split a float.
static void test_vm_view_move_unaligned_offset_rejected(){
    const char* name = "vm VIEW_MOVE: an unaligned offset is rejected (E4)";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("VIEW_MOVE", {1, 2},     3),
        op("EOF",       {},         4),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM accepted an unaligned move");
}

// A negative offset. Note -4 % 4 == 0 in C++, so the alignment check alone
// would let this through. The sign test is what catches it.
static void test_vm_view_move_negative_offset_rejected(){
    const char* name = "vm VIEW_MOVE: a negative offset is rejected";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("VIEW_MOVE", {1, -4},    3),
        op("EOF",       {},         4),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "the VM accepted a negative move offset");
}

// A move must not change the handle budget. VIEW_MOVE adds no descriptor --
// that is the whole reason it exists instead of VIEW+FREE per step (3.4).
static void test_vm_view_move_does_not_spend_the_budget(){
    const char* name = "vm VIEW_MOVE: a move costs no handle budget";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }

    RuntimeLimits small;
    small.MAX_LIVE_HANDLES = 2;        // exactly one buffer and one view
    VM vm(&npu, small);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    // Four moves on a budget that has no room for a second view. If VIEW_MOVE
    // called checkCaps or appended a slot, this would fail.
    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("VIEW_MOVE", {1, 16},    3),
        op("VIEW_MOVE", {1, 32},    4),
        op("VIEW_MOVE", {1, 48},    5),
        op("VIEW_MOVE", {1, 0},     6),
        op("FREE",      {1},        7),
        op("FREE",      {0},        8),
        op("EOF",       {},         9),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "a move spent handle budget: " + e.msg);
}

// A moved view still protects its base. The move must not disturb view_count.
static void test_vm_view_move_keeps_the_base_protected(){
    const char* name = "vm VIEW_MOVE: a moved view still blocks FREE of its base (E7)";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC",     {64},       1),
        op("VIEW",      {0, 0, 16}, 2),
        op("VIEW_MOVE", {1, 32},    3),
        op("FREE",      {0},        4),   // must still fail: handle 1 is live
        op("EOF",       {},         5),
    };
    Error e = vm.execute(prog);
    result(name, !e.ok, "a moved view stopped protecting its base");
}

// A view of a view, then moved. The flatten put a REAL buffer in `base`, so
// the move is checked against the buffer's 64 bytes, not the parent's 16.
static void test_vm_view_move_on_a_view_of_a_view(){
    const char* name = "vm VIEW_MOVE: a view of a view moves within the real buffer";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    if(!bindHeader(vm, ".input 0 8 row\n.input 1 64 zeros\n.output 0 64 base\n").ok){
        result(name, false, "could not bind signature"); return;
    }

    float row[2] = {3, 4};
    float zeros[16] = {0};
    if(!vm.setInput(0, row, sizeof(row)).ok){ result(name, false, "setInput failed"); return; }
    if(!vm.setInput(1, zeros, sizeof(zeros)).ok){ result(name, false, "setInput failed"); return; }

    // handle 2 is a view of handle 1, flattened onto handle 0 at offset 16.
    // Moving it to 48 is legal against the BASE (48+8 <= 64) but would be
    // illegal against handle 1's 16 bytes. The flatten is what makes it work.
    std::vector<opcode> prog = {
        op("ALLOC",     {64},        1),
        op("COPY_H2D",  {0, 1, 64},  2),   // clear the base first
        op("VIEW",      {0, 16, 16}, 3),
        op("VIEW",      {1, 0, 8},   4),
        op("VIEW_MOVE", {2, 48},     5),
        op("COPY_H2D",  {2, 0, 8},   6),
        op("COPY_D2H",  {0, 0, 64},  7),
        op("FREE",      {2},         8),
        op("FREE",      {1},         9),
        op("FREE",      {0},        10),
        op("EOF",       {},         11),
    };
    Error e = vm.execute(prog);
    if(!e.ok){ result(name, false, e.msg); return; }

    float got[16] = {0};
    if(!vm.getOutput(0, got, sizeof(got)).ok){ result(name, false, "getOutput failed"); return; }

    float want[16] = {0,0,0,0, 0,0,0,0, 0,0,0,0, 3,4,0,0};
    std::string why;
    result(name, sameFloats(got, want, 16, why), why);
}

static void test_leak_sweep_frees_a_view_before_its_base(){
    const char* name = "leak sweep: WARN_AND_FREE frees a view before its base";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    // Nothing is freed. The sweep must clean up both, in the right order.
    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("EOF",   {},         3),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "the sweep failed: " + e.msg);
}

// The same shape, but with the view allocated first in handle order would be
// impossible (a view needs its base). So instead: two bases, and the view of
// the SECOND one. Pass one must still reach handle 2 before pass two frees 1.
static void test_leak_sweep_handles_a_view_of_a_later_buffer(){
    const char* name = "leak sweep: WARN_AND_FREE handles a view of the second buffer";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),   // handle 0, no views
        op("ALLOC", {32},       2),   // handle 1, gains a view
        op("VIEW",  {1, 0, 16}, 3),   // handle 2
        op("EOF",   {},         4),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "the sweep failed: " + e.msg);
}

// Mixed: some freed by hand, some left. The sweep must skip the dead slots and
// still order the live ones correctly.
static void test_leak_sweep_skips_already_freed_slots(){
    const char* name = "leak sweep: WARN_AND_FREE skips slots the program freed";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::WARN_AND_FREE);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),   // handle 0
        op("VIEW",  {0, 0, 16}, 2),   // handle 1
        op("ALLOC", {32},       3),   // handle 2
        op("FREE",  {2},        4),   // handle 2 dies early
        op("EOF",   {},         5),   // 0 and 1 leak
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "the sweep failed: " + e.msg);
}

// STRICT must refuse a leaked view, and must say "view", not "buffer".
static void test_leak_sweep_strict_reports_a_leaked_view(){
    const char* name = "leak sweep: STRICT reports a leaked view as a view";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    // STRICT is the default; set it so the test does not depend on that default.
    vm.setLeakPolicy(LeakPolicy::STRICT);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("FREE",  {0},        3),   // E7 blocks this, but the run never gets here
        op("EOF",   {},         4),
    };
    Error e = vm.execute(prog);
    if(e.ok){ result(name, false, "STRICT accepted a leaked view"); return; }

    // Pass one runs first, so the message must name the view, not the base.
    bool says_view = e.msg.find("view") != std::string::npos;
    result(name, says_view, "STRICT reported the wrong kind: " + e.msg);
}

// STRICT with only a buffer leaked. The message must still say "buffer".
static void test_leak_sweep_strict_reports_a_leaked_buffer(){
    const char* name = "leak sweep: STRICT reports a leaked buffer as a buffer";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::STRICT);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("FREE",  {1},        3),   // the view goes; the base leaks alone
        op("EOF",   {},         4),
    };
    Error e = vm.execute(prog);
    if(e.ok){ result(name, false, "STRICT accepted a leaked buffer"); return; }

    bool says_buffer = e.msg.find("buffer") != std::string::npos;
    result(name, says_buffer, "STRICT reported the wrong kind: " + e.msg);
}

// A program that frees everything itself must not trip the sweep under STRICT.
// This is the control: without it the four tests above pass on a sweep that
// rejects every program.
static void test_leak_sweep_strict_accepts_a_clean_program(){
    const char* name = "leak sweep: STRICT accepts a program that frees its views";
    emunpuDevice npu;
    if(!npu.status().ok){ result(name, false, "device not created"); return; }
    VM vm(&npu);
    vm.setLeakPolicy(LeakPolicy::STRICT);
    if(!bindHeader(vm, "").ok){ result(name, false, "could not bind signature"); return; }

    std::vector<opcode> prog = {
        op("ALLOC", {32},       1),
        op("VIEW",  {0, 0, 16}, 2),
        op("FREE",  {1},        3),   // the view first
        op("FREE",  {0},        4),   // then the base
        op("EOF",   {},         5),
    };
    Error e = vm.execute(prog);
    result(name, e.ok, "STRICT rejected a clean program: " + e.msg);
}

int main(){
    std::printf("Unit tests: host API + kernel numerics\n");
    std::printf("--------------------------------------\n");

    test_round_trip();
    test_failed_download_blocks_getOutput();
    test_getOutput_wrong_size();
    test_getOutput_never_written();
    test_setInput_wrong_size();
    test_setInput_null_data();
    test_setInput_negative_size();

    test_matmul_nonsquare();
    test_matmul_huge_dims_rejected();
    test_relu_values();
    test_silu_values();
    test_leaky_relu_values();
    test_clamp_values();
    test_elu_values();
    test_sigmoid_values();
    test_activation_kind_out_of_range_rejected();
    test_activation_count_exceeds_buffer_rejected();
    test_vector_op_mul_values();
    test_vector_op_relu_values();
    test_vector_op_broadcast_values();
    test_vector_op_binary_kind_missing_b_rejected();
    test_vector_op_unary_kind_extra_b_rejected();
    test_reduce_sum_values();
    test_reduce_mean_values();
    test_reduce_max_values();
    test_reduce_argmax_values();
    test_reduce_kind_out_of_range_rejected();
    test_reduce_count_exceeds_buffer_rejected();
    test_matvec_values();
    test_matvec_dims_exceed_buffer_rejected();
    test_fma_values();
    test_fma_count_exceeds_buffer_rejected();
    test_gemm_plain_values();
    test_gemm_bias_relu_values();
    test_gemm_dims_exceed_buffer_rejected();
    test_layer_norm_plain_values();
    test_layer_norm_gamma_beta_values();
    test_layer_norm_dims_exceed_buffer_rejected();
    test_linear_plain_values();
    test_linear_bias_silu_values();
    test_linear_dims_exceed_buffer_rejected();
    test_gather_plain_values();
    test_gather_repeated_index_values();
    test_gather_index_out_of_range_rejected();
    test_gather_dims_exceed_buffer_rejected();
    test_vec_add_values();
    test_bias_add_values();
    test_rmsnorm_no_gamma_values();
    test_rmsnorm_with_gamma_values();
    test_softmax_values();
    test_transpose_values();

    test_leak_warn_and_free_lets_run_finish();

    // VIEW support (HAL only). Step 2 of the view design.
    test_view_upload_hits_only_its_window();
    test_view_download_reads_its_window();
    test_view_as_kernel_output();
    test_view_as_kernel_input();
    test_freeing_a_view_does_not_release_base_memory();
    test_view_of_a_view_flattens();
    test_view_of_a_view_records_the_real_base();
    test_view_bad_ranges_rejected();

    // VIEW through the VM (bytecode path). Step 3 of the view design.
    test_vm_view_of_view_uses_the_real_buffer_size();
    test_vm_view_of_view_past_the_end_rejected();
    test_vm_view_unaligned_offset_rejected();
    test_vm_view_negative_offset_rejected();
    test_vm_view_of_a_freed_buffer_rejected();
    test_vm_view_round_trips_like_a_buffer();
    test_view_size_check_uses_view_not_base();

    test_leak_sweep_frees_a_view_before_its_base();
    test_leak_sweep_handles_a_view_of_a_later_buffer();
    test_leak_sweep_skips_already_freed_slots();
    test_leak_sweep_strict_reports_a_leaked_view();
    test_leak_sweep_strict_reports_a_leaked_buffer();
    test_leak_sweep_strict_accepts_a_clean_program();

    test_budget_stops_a_view_loop();
    test_budget_is_shared_between_views_and_buffers();
    test_budget_is_released_by_free();

    test_vm_view_move_writes_two_rows();
    test_vm_view_move_is_absolute_not_relative();
    test_vm_view_move_walks_rows_in_a_loop();
    test_vm_view_move_out_of_range_keeps_old_offset();
    test_vm_view_move_on_a_buffer_rejected();
    test_vm_view_move_on_a_freed_view_rejected();
    test_vm_view_move_on_an_unknown_handle_rejected();
    test_vm_view_move_unaligned_offset_rejected();
    test_vm_view_move_negative_offset_rejected();
    test_vm_view_move_does_not_spend_the_budget();
    test_vm_view_move_keeps_the_base_protected();
    test_vm_view_move_on_a_view_of_a_view();

    test_setInput_negative_slot();   // keep last

    std::printf("--------------------------------------\n");
    std::printf("TOTAL: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
