#!/usr/bin/env python3
"""Independent reference interpreter for the bytecode-contract.md format.

Built directly from runtime/doc/bytecode-contract.md's written spec, not
from the runtime's own C++ source (hal/emunpu_device.cpp) -- the whole
point of this file is that it is an independent check, not a copy of the
thing it verifies. A bug baked into both would otherwise agree with
itself.

Covers every op_id the middle end currently emits: 0 (MATMUL), 1 (VEC_ADD),
2 (RELU), 4 (RMS_NORM), 5 (SOFTMAX), 7 (ACTIVATION, kinds RELU/SiLU),
8 (VECTOR_OP, kinds ADD/MUL), 12 (GEMM_OP, with transpose_b), 15
(GATHER_OP), plus the VIEW instruction (read-only: this interpreter copies
the sliced bytes rather than aliasing them, which is fine for every
current use -- every view here is read from, never written to).

Usage:
    python3 reference_interpreter.py <bytecode.bc.txt> <data.txt> [run_with_data_path|-]

<data.txt> is the same named-weight-file format run_with_data.cpp reads:
one block per input name, "<name> <count>" then that many values.

run_with_data_path is the real run_with_data binary to cross-check
against (e.g. ~/fyp-builds/runtime/run_with_data). Pass "-" (or omit it)
to just print this script's own computed outputs without running the
real VM. Given a real path, this script runs both, diffs every output
value, and reports PASS/FAIL per output name -- a single command that
verifies every logit.
"""
import sys
import math
import struct
import subprocess


def parse_bytecode(path):
    inputs, outputs, instrs = [], [], []
    with open(path) as f:
        for line in f:
            line = line.split("//")[0].strip()
            if not line or line.startswith(".version"):
                continue
            if line.startswith(".input"):
                _, slot, nbytes, name = line.split(None, 3)
                inputs.append((int(slot), int(nbytes), name))
            elif line.startswith(".output"):
                _, slot, nbytes, name = line.split(None, 3)
                outputs.append((int(slot), int(nbytes), name))
            else:
                instrs.append(line.split())
    return inputs, outputs, instrs


def load_data(path):
    data = {}
    with open(path) as f:
        tokens = f.read().split()
    i = 0
    while i < len(tokens):
        name = tokens[i]
        count = int(tokens[i + 1])
        values = [float(v) for v in tokens[i + 2:i + 2 + count]]
        data[name] = values
        i += 2 + count
    return data


def f32_bits_to_float(bits):
    return struct.unpack('<f', struct.pack('<i', bits))[0]


def sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def interpret(bc_path, data_path):
    inputs, outputs, instrs = parse_bytecode(bc_path)
    named_data = load_data(data_path)
    name_of_slot = {slot: name for slot, _, name in inputs}

    buffers = {}
    next_buf = [0]

    def alloc(nbytes):
        bid = next_buf[0]
        next_buf[0] += 1
        buffers[bid] = [0.0] * (nbytes // 4)
        return bid

    out_arrays = {}

    for tok in instrs:
        op = tok[0]
        if op == "ALLOC":
            alloc(int(tok[1]))
        elif op == "FREE":
            pass
        elif op == "VIEW":
            base, offset, length = int(tok[1]), int(tok[2]), int(tok[3])
            start = offset // 4
            count = length // 4
            bid = alloc(length)
            buffers[bid] = list(buffers[base][start:start + count])
        elif op == "COPY_H2D":
            buf, slot, nbytes = int(tok[1]), int(tok[2]), int(tok[3])
            name = name_of_slot[slot]
            values = named_data.get(name)
            if values is None:
                raise SystemExit(f"reference interpreter: no data for input '{name}'")
            buffers[buf] = list(values[:nbytes // 4])
        elif op == "COPY_D2H":
            slot, buf, nbytes = int(tok[1]), int(tok[2]), int(tok[3])
            out_arrays[slot] = list(buffers[buf][:nbytes // 4])
        elif op == "EOF":
            break
        elif op == "LAUNCH":
            args = [int(x) for x in tok[1:]]
            op_id = args[0]
            n_buf = args[1]
            bufs = args[2:2 + n_buf]
            n_scalar = args[2 + n_buf]
            scalars = args[3 + n_buf: 3 + n_buf + n_scalar]

            if op_id == 0:  # MATMUL: A,B,C ; M,N,K
                a, b, c = bufs
                M, N, K = scalars
                A, B = buffers[a], buffers[b]
                C = [0.0] * (M * N)
                for i in range(M):
                    for j in range(N):
                        C[i * N + j] = sum(A[i * K + k] * B[k * N + j] for k in range(K))
                buffers[c] = C

            elif op_id == 1:  # VEC_ADD: A,B,C ; count
                a, b, c = bufs
                (count,) = scalars
                A, B = buffers[a], buffers[b]
                buffers[c] = [A[i] + B[i] for i in range(count)]

            elif op_id == 2:  # RELU: A,C ; count
                a, c = bufs
                (count,) = scalars
                A = buffers[a]
                buffers[c] = [max(0.0, v) for v in A[:count]]

            elif op_id == 4:  # RMS_NORM: A,[gamma,]C ; rows,width,eps_bits
                rows, width, eps_bits = scalars
                eps = f32_bits_to_float(eps_bits)
                if n_buf == 3:
                    a, gamma_b, c = bufs
                    gamma = buffers[gamma_b]
                else:
                    a, c = bufs
                    gamma = [1.0] * width
                A = buffers[a]
                C = [0.0] * (rows * width)
                for r in range(rows):
                    row = A[r * width:(r + 1) * width]
                    ms = sum(v * v for v in row) / width
                    denom = math.sqrt(ms + eps)
                    for i in range(width):
                        C[r * width + i] = (row[i] / denom) * gamma[i]
                buffers[c] = C

            elif op_id == 5:  # SOFTMAX: A,C ; rows,width,log_softmax
                a, c = bufs
                rows, width, log_softmax = scalars
                A = buffers[a]
                C = [0.0] * (rows * width)
                for r in range(rows):
                    row = A[r * width:(r + 1) * width]
                    m = max(row)
                    exps = [math.exp(v - m) for v in row]
                    s = sum(exps)
                    for i in range(width):
                        val = exps[i] / s
                        C[r * width + i] = math.log(val) if log_softmax else val
                buffers[c] = C

            elif op_id == 7:  # ACTIVATION: A,C ; count,kind,alpha_bits,beta_bits
                a, c = bufs
                count, kind, alpha_bits, beta_bits = scalars
                A = buffers[a]
                if kind == 8:  # SILU
                    C = [v * sigmoid(v) for v in A[:count]]
                elif kind == 0:  # RELU
                    C = [max(0.0, v) for v in A[:count]]
                else:
                    raise NotImplementedError(f"ACTIVATION kind {kind}")
                buffers[c] = C

            elif op_id == 8:  # VECTOR_OP: A,[B,]C ; count,kind,bcast_period
                count, kind, bcast_period = scalars
                if n_buf == 3:
                    a, b, c = bufs
                    A, B = buffers[a], buffers[b]
                    period = bcast_period if bcast_period != 0 else count
                    if kind == 0:   # ADD
                        C = [A[i] + B[i % period] for i in range(count)]
                    elif kind == 2:  # MUL
                        C = [A[i] * B[i % period] for i in range(count)]
                    else:
                        raise NotImplementedError(f"VECTOR_OP kind {kind}")
                else:
                    a, c = bufs
                    C = list(buffers[a][:count])
                buffers[c] = C

            elif op_id == 12:  # GEMM_OP: A,B,[bias,]C ; M,K,N,transpose_b,fuse_relu
                M, K, N, transpose_b, fuse_relu = scalars
                if n_buf == 4:
                    a, b, bias_b, c = bufs
                    bias = buffers[bias_b]
                else:
                    a, b, c = bufs
                    bias = [0.0] * N
                A, B = buffers[a], buffers[b]
                C = [0.0] * (M * N)
                for i in range(M):
                    for j in range(N):
                        if transpose_b:
                            s = sum(A[i * K + k] * B[j * K + k] for k in range(K))
                        else:
                            s = sum(A[i * K + k] * B[k * N + j] for k in range(K))
                        s += bias[j]
                        if fuse_relu:
                            s = max(0.0, s)
                        C[i * N + j] = s
                buffers[c] = C

            elif op_id == 15:  # GATHER_OP: table,indices,C ; table_rows,count,width
                table_b, indices_b, c = bufs
                table_rows, count, width = scalars
                table, indices = buffers[table_b], buffers[indices_b]
                C = [0.0] * (count * width)
                for i in range(count):
                    idx = int(indices[i])
                    if idx < 0 or idx >= table_rows:
                        raise SystemExit(f"reference interpreter: GATHER index {idx} out of range")
                    for j in range(width):
                        C[i * width + j] = table[idx * width + j]
                buffers[c] = C

            else:
                raise NotImplementedError(f"op_id {op_id}")

    results = {}
    for slot, nbytes, name in outputs:
        results[name] = out_arrays[slot]
    return results


def run_real_vm(host, bc_path, data_path):
    proc = subprocess.run([host, bc_path, data_path], capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"run_with_data failed:\n{proc.stdout}\n{proc.stderr}")
    real = {}
    for line in proc.stdout.splitlines():
        if line.startswith("output slot"):
            name = line.split("(", 1)[1].split(")", 1)[0]
            values = [float(v) for v in line.split(":", 1)[1].split()]
            real[name] = values
    return real


def print_table(name, values, rows, cols):
    """Prints `values` (flat, row-major) as a rows x cols grid, one line
    per row, fixed-width columns -- the shape bytecode's own header never
    carries (it only ever declares a byte count), so the caller supplies
    it explicitly via --shape."""
    print(f"{name} [{rows} x {cols}]:")
    width = max(len(f"{v:.6g}") for v in values) if values else 1
    for r in range(rows):
        row = values[r * cols:(r + 1) * cols]
        print("  " + "  ".join(f"{v:.6g}".rjust(width) for v in row))


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--shape")]
    shape_arg = next((a for a in sys.argv[1:] if a.startswith("--shape")), None)
    shape = None
    if shape_arg is not None:
        value = shape_arg.split("=", 1)[1] if "=" in shape_arg else None
        if value is None:
            idx = sys.argv.index(shape_arg)
            value = sys.argv[idx + 1]
            args = [a for a in args if a != value]
        rows_str, cols_str = value.lower().split("x")
        shape = (int(rows_str), int(cols_str))

    if len(args) < 2:
        print(f"usage: {sys.argv[0]} <bytecode.bc.txt> <data.txt> [run_with_data_path|-] [--shape ROWSxCOLS]")
        sys.exit(2)

    bc_path, data_path = args[0], args[1]
    host = args[2] if len(args) > 2 else "-"

    computed = interpret(bc_path, data_path)

    if host == "-":
        for name, values in computed.items():
            print(f"{name}:", " ".join(f"{v:.6g}" for v in values))
            if shape:
                print_table(name, values, *shape)
        return

    real = run_real_vm(host, bc_path, data_path)

    all_ok = True
    for name, expected in computed.items():
        actual = real.get(name)
        if actual is None:
            print(f"FAIL  {name}: real VM produced no output with this name")
            all_ok = False
            continue
        if len(actual) != len(expected):
            print(f"FAIL  {name}: length mismatch ({len(actual)} vs {len(expected)})")
            all_ok = False
            continue
        mismatches = [
            (i, a, e) for i, (a, e) in enumerate(zip(actual, expected))
            if abs(a - e) > 1e-3 + 1e-4 * abs(e)
        ]
        if mismatches:
            i, a, e = mismatches[0]
            print(f"FAIL  {name}: {len(mismatches)}/{len(actual)} values differ, "
                  f"e.g. index {i}: real={a} vs. reference={e}")
            all_ok = False
        else:
            print(f"PASS  {name}: all {len(actual)} values match "
                  f"(real VM vs. independent reimplementation)")
        if shape:
            print_table(f"{name} (real VM)", actual, *shape)

    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
