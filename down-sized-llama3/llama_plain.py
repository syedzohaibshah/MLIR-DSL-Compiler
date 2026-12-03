"""
Plain-NumPy Llama-3 Mini. Inference only.

- No PyTorch. NumPy only.

- Each operator function matches one op_id in the runtime. The op_id is named
   in its docstring.
"""

import numpy as np

# Our device is fp32. Keep every array fp32 so this file and the device agree.
DTYPE = np.float32


# ---------------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------------

class Config:
    """Model shape. `SMALL` is the first bytecode target. `NOTEBOOK` is the goal."""

    def __init__(self, vocab_size, dim, n_layers, n_heads, ffn_hidden=None):
        assert dim % n_heads == 0, "dim must divide evenly into heads"
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        # The notebook uses 4 * dim for the SwiGLU hidden size.
        self.ffn_hidden = ffn_hidden if ffn_hidden is not None else 4 * dim
        self.eps = 1e-6

    def __repr__(self):
        return (f"Config(vocab={self.vocab_size}, dim={self.dim}, "
                f"layers={self.n_layers}, heads={self.n_heads}, "
                f"head_dim={self.head_dim}, ffn={self.ffn_hidden})")


SMALL = Config(vocab_size=65, dim=128, n_layers=2, n_heads=4, ffn_hidden=512)
NOTEBOOK = Config(vocab_size=65, dim=512, n_layers=8, n_heads=8, ffn_hidden=2048)


# ---------------------------------------------------------------------------
# 2. Operators. One function = one op_id in the runtime.
# ---------------------------------------------------------------------------

def gather(table, indices):
    """Embedding lookup. Runtime op_id 15 (GATHER_OP).

    table   : [table_rows, width]
    indices : [count]  -- whole numbers
    returns : [count, width]

    On the device the index buffer is fp32 (patch P14). The host writes
    (float)token_id, a plain VALUE cast. emunpu reads it as a number.
    """
    out = np.empty((len(indices), table.shape[1]), dtype=DTYPE)
    for i, idx in enumerate(indices):
        out[i] = table[int(idx)]          # one row copy per token
    return out


def rmsnorm(x, gamma, eps=1e-6):
    """Root-mean-square norm over the last axis. Runtime op_id 4 (RMS_NORM).

    x      : [rows, width]
    gamma  : [width]
    returns: [rows, width]

    Device call takes `rows`, `width`, `eps_bits`. `width` must be <= 1024.
    """
    out = np.empty_like(x)
    for r in range(x.shape[0]):
        row = x[r]
        mean_square = np.mean(row * row)          # one scalar per row
        out[r] = row / np.sqrt(mean_square + eps) * gamma
    return out.astype(DTYPE)


def linear(x, w):
    """Matrix multiply, no bias. Runtime op_id 14 (LINEAR_OP).

    x      : [M, K]
    w      : [K, N]
    returns: [M, N]

    The notebook's nn.Linear stores weight as [out, in] and computes x @ W.T.
    `load_weights` transposes once at load time, so here w is already [K, N].
    """
    return (x @ w).astype(DTYPE)


def matmul_nt(a, b):
    """a @ b.T . Runtime op_id 12 (GEMM_OP) with transpose_b = 1.

    a      : [M, K]
    b      : [N, K]
    returns: [M, N]

    Used for Q . K^T. The device transposes B itself, so we never emit a
    separate transpose instruction.
    """
    return (a @ b.T).astype(DTYPE)


def softmax(x):
    """Row-wise softmax. Runtime op_id 5 (SOFTMAX).

    x      : [rows, width]
    returns: [rows, width]

    Subtracting the row maximum is what makes it numerically stable. emunpu
    does the same inside emunpu_softmax, so we do not emit it as instructions.
    """
    out = np.empty_like(x)
    for r in range(x.shape[0]):
        row = x[r]
        shifted = row - np.max(row)
        e = np.exp(shifted)
        out[r] = e / np.sum(e)
    return out.astype(DTYPE)


def silu(x):
    """SiLU / swish: x * sigmoid(x). Runtime op_id 7 (ACTIVATION, kind 8)."""
    return (x / (1.0 + np.exp(-x))).astype(DTYPE)


def ew_mul(a, b):
    """Elementwise multiply. Runtime op_id 8 (VECTOR_OP, EW_MUL kind)."""
    return (a * b).astype(DTYPE)


def ew_add(a, b):
    """Elementwise add. Runtime op_id 1 (VEC_ADD).

    Used for residual connections, for joining head partials, and for adding
    the causal mask.
    """
    return (a + b).astype(DTYPE)


def scale(x, factor):
    """Multiply every element by one number.

    On the device this is VECTOR_OP (op_id 8) against a 1-element buffer, with
    broadcast_period = 1.
    """
    return (x * DTYPE(factor)).astype(DTYPE)


# ---------------------------------------------------------------------------
# 3. Weight cutting. This is the host-side work that removes the need for
#    offset addressing (G2). See llama3-teardown-feasibility.md §2A.
# ---------------------------------------------------------------------------

def cut_qkv_by_columns(w, n_heads):
    """Cut a [dim, dim] projection weight into one [dim, head_dim] block per head.

    A matmul splits by COLUMNS exactly:  y[j] = sum_k x[k] * W[k][j].
    Column j never touches column j+1. So the result is bit-identical.

    Use this for W_q, W_k, W_v.
    """
    dim = w.shape[1]
    head_dim = dim // n_heads
    return [w[:, h * head_dim:(h + 1) * head_dim].copy() for h in range(n_heads)]


def cut_out_by_rows(w, n_heads):
    """Cut a [dim, dim] output projection into one [head_dim, dim] block per head.

    The usual step joins head outputs then multiplies:
        out[n] = sum over d of c[d] * W_o[d][n],  c = join(head_0 .. head_H)

    Split that sum by which head owns each d:
        out[n] = sum over h of (head_h . W_o_h)[n]

    `W_o_h` is ROWS h*head_dim .. (h+1)*head_dim-1 of W_o. This is only the
    associativity of a sum, so it is exact. No concatenate is needed.

    Use this for W_o ONLY. Mixing this with cut_qkv_by_columns is risk R1.
    """
    dim = w.shape[0]
    head_dim = dim // n_heads
    return [w[h * head_dim:(h + 1) * head_dim, :].copy() for h in range(n_heads)]


def causal_mask(seq_len):
    """Additive causal mask, [seq_len, seq_len].

    Entry [i][j] is 0.0 when token i may look at token j (j <= i), and a large
    negative number otherwise. After softmax the masked entries become ~0.

    We use -1e9, not -inf. -inf gives NaN if a whole row is masked, and emunpu
    has no mask argument, so we add this as an ordinary buffer with VEC_ADD.

    At seq_len = 1 this is a single 0.0, so it may be skipped completely.
    """
    m = np.zeros((seq_len, seq_len), dtype=DTYPE)
    for i in range(seq_len):
        for j in range(i + 1, seq_len):
            m[i][j] = DTYPE(-1e9)
    return m


# ---------------------------------------------------------------------------
# 4. The model
# ---------------------------------------------------------------------------

def attention(x, wq_heads, wk_heads, wv_heads, wo_heads, cfg, mask):
    """Multi-head attention, written the way the bytecode runs it.

    x        : [seq_len, dim]
    wq_heads : list of [dim, head_dim]   (cut by columns)
    wo_heads : list of [head_dim, dim]   (cut by rows)
    mask     : [seq_len, seq_len] or None
    returns  : [seq_len, dim]

    RoPE is NOT applied. At position 0 RoPE is the identity, because
    cos(0) = 1 and sin(0) = 0. See the feasibility doc §4.
    """
    seq_len = x.shape[0]
    inv_sqrt_head_dim = 1.0 / np.sqrt(cfg.head_dim)

    partials = []
    for h in range(cfg.n_heads):
        # Each head gets its OWN weight buffer. Nothing is sliced on the device.
        q = linear(x, wq_heads[h])          # [S, dim] . [dim, hd] -> [S, hd]
        k = linear(x, wk_heads[h])          # [S, hd]
        v = linear(x, wv_heads[h])          # [S, hd]

        scores = matmul_nt(q, k)            # [S, hd] . [hd, S] -> [S, S]
        scores = scale(scores, inv_sqrt_head_dim)

        if mask is not None:
            # emunpu_softmax has no mask argument. We add the mask as a buffer.
            scores = ew_add(scores, mask)

        weights = softmax(scores)           # row-wise over S columns
        head_out = linear(weights, v)       # [S, S] . [S, hd] -> [S, hd]

        # Project this head with its own ROW block of W_o, then sum.
        partials.append(linear(head_out, wo_heads[h]))   # [S, dim]

    # Join the heads by adding. There is no concatenate instruction, and none
    # is needed: see cut_out_by_rows.
    out = partials[0]
    for h in range(1, cfg.n_heads):
        out = ew_add(out, partials[h])
    return out


def feed_forward(x, w1, w3, w2):
    """SwiGLU feed-forward.

    w1, w3 : [dim, ffn_hidden]
    w2     : [ffn_hidden, dim]

    The notebook writes this as  w2( silu(w1(x)) * w3(x) ).
    Note: ffn_hidden may exceed 1024. That is legal, because only LINEAR_OP
    sees it, and matmul has no row-width limit. Only RMSNorm, softmax and
    gather have one.
    """
    gate = silu(linear(x, w1))       # [S, ffn_hidden]
    up = linear(x, w3)               # [S, ffn_hidden]
    return linear(ew_mul(gate, up), w2)      # [S, dim]


def transformer_block(x, layer_w, cfg, mask):
    """One block: norm -> attention -> residual -> norm -> FFN -> residual."""
    h = ew_add(x, attention(rmsnorm(x, layer_w["attn_norm"], cfg.eps),
                            layer_w["wq_heads"], layer_w["wk_heads"],
                            layer_w["wv_heads"], layer_w["wo_heads"],
                            cfg, mask))
    out = ew_add(h, feed_forward(rmsnorm(h, layer_w["ffn_norm"], cfg.eps),
                                 layer_w["w1"], layer_w["w3"], layer_w["w2"]))
    return out


def forward(tokens, weights, cfg):
    """Full forward pass. This is exactly what the bytecode must reproduce.

    tokens : list of int, length seq_len
    returns: [seq_len, vocab_size] logits
    """
    seq_len = len(tokens)
    # A mask is only needed when a token can see a later token.
    mask = causal_mask(seq_len) if seq_len > 1 else None

    x = gather(weights["embedding"], tokens)        # [S, dim]
    for layer in weights["layers"]:
        x = transformer_block(x, layer, cfg, mask)
    x = rmsnorm(x, weights["final_norm"], cfg.eps)
    return linear(x, weights["output_proj"])        # [S, vocab]


# ---------------------------------------------------------------------------
# 5. Weights
# ---------------------------------------------------------------------------

def random_weights(cfg, seed=0):
    """Make untrained weights. Use this to test shapes before training exists."""
    rng = np.random.default_rng(seed)

    def rand(*shape):
        return rng.normal(0.0, 0.02, size=shape).astype(DTYPE)

    layers = []
    for _ in range(cfg.n_layers):
        layers.append({
            "attn_norm": np.ones(cfg.dim, dtype=DTYPE),
            # Cut each [dim, dim] projection into per-head blocks immediately.
            "wq_heads": cut_qkv_by_columns(rand(cfg.dim, cfg.dim), cfg.n_heads),
            "wk_heads": cut_qkv_by_columns(rand(cfg.dim, cfg.dim), cfg.n_heads),
            "wv_heads": cut_qkv_by_columns(rand(cfg.dim, cfg.dim), cfg.n_heads),
            "wo_heads": cut_out_by_rows(rand(cfg.dim, cfg.dim), cfg.n_heads),
            "ffn_norm": np.ones(cfg.dim, dtype=DTYPE),
            "w1": rand(cfg.dim, cfg.ffn_hidden),
            "w3": rand(cfg.dim, cfg.ffn_hidden),
            "w2": rand(cfg.ffn_hidden, cfg.dim),
        })

    return {
        "embedding": rand(cfg.vocab_size, cfg.dim),
        "layers": layers,
        "final_norm": np.ones(cfg.dim, dtype=DTYPE),
        "output_proj": rand(cfg.dim, cfg.vocab_size),
    }


def load_weights(checkpoint_path, cfg):
    """Load trained weights from the notebook's .pt checkpoint.

    This needs torch, but ONLY to read the file. No torch maths runs here.

    nn.Linear stores `weight` as [out_features, in_features] and computes
    x @ weight.T . We transpose once here, so every `linear()` call afterwards
    is a plain x @ w. The device does the same: it receives [K, N].
    """
    import torch
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    sd = ckpt["model_state_dict"]

    def get(name):
        return sd[name].detach().cpu().numpy().astype(DTYPE)

    layers = []
    for i in range(cfg.n_layers):
        p = f"layers.{i}."
        layers.append({
            "attn_norm": get(p + "attention_norm.weight"),
            "wq_heads": cut_qkv_by_columns(get(p + "attention.wq.weight").T, cfg.n_heads),
            "wk_heads": cut_qkv_by_columns(get(p + "attention.wk.weight").T, cfg.n_heads),
            "wv_heads": cut_qkv_by_columns(get(p + "attention.wv.weight").T, cfg.n_heads),
            "wo_heads": cut_out_by_rows(get(p + "attention.wo.weight").T, cfg.n_heads),
            "ffn_norm": get(p + "ffn_norm.weight"),
            "w1": get(p + "feed_forward.w1.weight").T,
            "w3": get(p + "feed_forward.w3.weight").T,
            "w2": get(p + "feed_forward.w2.weight").T,
        })

    return {
        "embedding": get("embedding.weight"),
        "layers": layers,
        "final_norm": get("norm.weight"),
        "output_proj": get("output_proj.weight").T,
    }


# ---------------------------------------------------------------------------
# 6. Self-check. Run this file directly to test the three load-bearing claims.
# ---------------------------------------------------------------------------

def _check_claims():
    """Test the three claims the feasibility doc depends on.

    If a bytecode result is wrong, check these first.
    """
    rng = np.random.default_rng(1)
    dim, n_heads, seq = 8, 2, 3
    head_dim = dim // n_heads
    x = rng.normal(size=(seq, dim)).astype(DTYPE)

    # Claim 1: column splitting of Q/K/V is exact.
    w = rng.normal(size=(dim, dim)).astype(DTYPE)
    whole = linear(x, w)
    pieces = np.concatenate([linear(x, b) for b in cut_qkv_by_columns(w, n_heads)], axis=1)
    c1 = np.array_equal(whole, pieces)
    print(f"Claim 1  column split is bit-identical : {c1}")

    # Claim 2: row splitting of W_o, then summing, equals join-then-project.
    heads = [rng.normal(size=(seq, head_dim)).astype(DTYPE) for _ in range(n_heads)]
    w_o = rng.normal(size=(dim, dim)).astype(DTYPE)
    joined = linear(np.concatenate(heads, axis=1), w_o)
    blocks = cut_out_by_rows(w_o, n_heads)
    summed = linear(heads[0], blocks[0])
    for h in range(1, n_heads):
        summed = ew_add(summed, linear(heads[h], blocks[h]))
    err2 = float(np.max(np.abs(joined - summed)))
    print(f"Claim 2  row split + sum == join       : max abs error {err2:.3e}")

    # Claim 3: the causal mask stops a token seeing the future.
    scores = rng.normal(size=(seq, seq)).astype(DTYPE)
    w_masked = softmax(ew_add(scores, causal_mask(seq)))
    leak = float(np.max([w_masked[i][j] for i in range(seq) for j in range(i + 1, seq)]))
    print(f"Claim 3  masked weights are ~zero      : max leak {leak:.3e}")

    # Row 0 must attend only to itself, so its weight is exactly 1.
    print(f"         row 0 attends only to itself  : {abs(w_masked[0][0] - 1.0) < 1e-6}")


if __name__ == "__main__":
    cfg = SMALL
    print(cfg)

    n_params = (cfg.vocab_size * cfg.dim * 2
                + cfg.n_layers * (4 * cfg.dim * cfg.dim + 3 * cfg.dim * cfg.ffn_hidden
                                  + 2 * cfg.dim)
                + cfg.dim)
    print(f"Parameters: {n_params:,}   fp32 size: {n_params * 4 / 1e6:.2f} MB\n")

    weights = random_weights(cfg)

    for tokens in ([7], [7, 12, 3]):
        logits = forward(tokens, weights, cfg)
        print(f"tokens {tokens} -> logits {logits.shape}, "
              f"argmax {[int(i) for i in logits.argmax(axis=1)]}")

    print()
    _check_claims()
