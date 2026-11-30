#!/usr/bin/env python3
"""One layer's weight products for Q996's S: each product's shape in full and each card's share under tensor split.

Reproduces Miner Llama's tensor-split rule (`llama_meta_device_get_split_state` in src/llama-model.cpp, fork branch
pascal-p106-v5 at 2d839da1d) for the two layers of each model that the C1221 bench times: which axis a weight is cut
along, its segments, the granularity (a multiple of the quant block of the tensor that sets it, and of 128), and the
rows each of N cards gets with an even split (`-ts 1,1,...` or none). Weights the rule leaves whole ("mirrored") are
listed once, at full size: every card runs them whole.

Writes shapes.tsv (one row a product), layer_bytes.tsv (the weight bytes one token reads in each layer, in full
and on each card), cases.tsv (one row a timed shape: each product in full and at each distinct
non-zero share, at 1, 4 and 256 tokens; products of both layers with the same type and shape share a row) and
cases.inc (the same rows as the C++ list of make_test_cases_ninth() in tests/test-backend-ops.cpp).

Usage: python3 -I split_shares.py <out folder> [n_cards, default 9]
"""
import math
import struct
import sys

# ggml block sizes of the types used here
BLCK = {"F32": 1, "F16": 1, "BF16": 1, "Q8_0": 32, "Q4_0": 32, "Q5_0": 32, "IQ4_NL": 32, "Q2_0": 64,
        "Q3_K": 256, "Q4_K": 256, "Q5_K": 256, "Q6_K": 256, "IQ4_XS": 256}

# hyperparameters from the GGUF headers (README: where each came from)
MODELS = {
    "fn": dict(name="Qwen3.8-Flash-Next (Swift GSQ-RCO Q2_0)", n_embd=2560, n_head=24, n_head_kv=2, head_k=256,
               head_v=256, d_state=128, n_group=16, dt_rank=48, n_expert=512, n_used=10, n_ff_exp=640),
    "q36": dict(name="Qwen3.6-35B-A3B (Q4_K_M)", n_embd=2048, n_head=16, n_head_kv=2, head_k=256, head_v=256,
                d_state=128, n_group=16, dt_rank=32, n_expert=256, n_used=8, n_ff_exp=512),
}

# (model, layer, kind, tensor, type, ne0 x ne1 [x ne2]); types are the file's own (README)
LAYERS = [
    # Flash-Next layer 25 (GDN, the file's most common types), Swift GSQ-RCO Q2_0
    ("fn", 25, "gdn", "attn_qkv", "Q3_K", (2560, 10240)),
    ("fn", 25, "gdn", "attn_gate", "Q3_K", (2560, 6144)),
    ("fn", 25, "gdn", "ssm_alpha", "BF16", (2560, 48)),
    ("fn", 25, "gdn", "ssm_beta", "BF16", (2560, 48)),
    ("fn", 25, "gdn", "ssm_out", "IQ4_XS", (6144, 2560)),
    ("fn", 25, "gdn", "hc_attn_down", "BF16", (10240, 320)),
    ("fn", 25, "gdn", "hc_attn_up", "BF16", (320, 10240)),
    ("fn", 25, "gdn", "hc_attn_inject", "BF16", (10240, 4)),
    ("fn", 25, "gdn", "hc_ffn_down", "BF16", (10240, 320)),
    ("fn", 25, "gdn", "hc_ffn_up", "BF16", (320, 10240)),
    ("fn", 25, "gdn", "hc_ffn_inject", "BF16", (10240, 4)),
    ("fn", 25, "gdn", "ffn_gate_inp", "F32", (2560, 512)),
    ("fn", 25, "gdn", "ffn_gate_inp_shexp", "F32", (2560, 1)),
    ("fn", 25, "gdn", "ffn_gate_shexp", "Q2_0", (2560, 640)),
    ("fn", 25, "gdn", "ffn_up_shexp", "Q3_K", (2560, 640)),
    ("fn", 25, "gdn", "ffn_down_shexp", "Q2_0", (640, 2560)),
    ("fn", 25, "gdn", "ffn_gate_exps", "Q2_0", (2560, 640, 512)),
    ("fn", 25, "gdn", "ffn_up_exps", "Q2_0", (2560, 640, 512)),
    ("fn", 25, "gdn", "ffn_down_exps", "Q2_0", (640, 2560, 512)),
    # Flash-Next layer 19 (full attention, with the QSA indexer)
    ("fn", 19, "attn", "attn_q", "Q3_K", (2560, 12288)),
    ("fn", 19, "attn", "attn_k", "Q3_K", (2560, 512)),
    ("fn", 19, "attn", "attn_v", "Q4_K", (2560, 512)),
    ("fn", 19, "attn", "attn_output", "Q4_K", (6144, 2560)),
    ("fn", 19, "attn", "indexer.q_proj", "BF16", (2560, 512)),
    ("fn", 19, "attn", "indexer.k_proj", "BF16", (2560, 128)),
    ("fn", 19, "attn", "hc_attn_down", "BF16", (10240, 320)),
    ("fn", 19, "attn", "hc_attn_up", "BF16", (320, 10240)),
    ("fn", 19, "attn", "hc_attn_inject", "BF16", (10240, 4)),
    ("fn", 19, "attn", "hc_ffn_down", "BF16", (10240, 320)),
    ("fn", 19, "attn", "hc_ffn_up", "BF16", (320, 10240)),
    ("fn", 19, "attn", "hc_ffn_inject", "BF16", (10240, 4)),
    ("fn", 19, "attn", "ffn_gate_inp", "F32", (2560, 512)),
    ("fn", 19, "attn", "ffn_gate_inp_shexp", "F32", (2560, 1)),
    ("fn", 19, "attn", "ffn_gate_shexp", "Q2_0", (2560, 640)),
    ("fn", 19, "attn", "ffn_up_shexp", "Q3_K", (2560, 640)),
    ("fn", 19, "attn", "ffn_down_shexp", "Q4_0", (640, 2560)),
    ("fn", 19, "attn", "ffn_gate_exps", "Q2_0", (2560, 640, 512)),
    ("fn", 19, "attn", "ffn_up_exps", "Q2_0", (2560, 640, 512)),
    ("fn", 19, "attn", "ffn_down_exps", "Q2_0", (640, 2560, 512)),
    # Qwen3.6-35B-A3B layer 0 (GDN; all 30 GDN layers have these types), Q4_K_M
    ("q36", 0, "gdn", "attn_qkv", "Q8_0", (2048, 8192)),
    ("q36", 0, "gdn", "attn_gate", "Q8_0", (2048, 4096)),
    ("q36", 0, "gdn", "ssm_alpha", "Q8_0", (2048, 32)),
    ("q36", 0, "gdn", "ssm_beta", "Q8_0", (2048, 32)),
    ("q36", 0, "gdn", "ssm_out", "Q8_0", (4096, 2048)),
    ("q36", 0, "gdn", "ffn_gate_inp", "F32", (2048, 256)),
    ("q36", 0, "gdn", "ffn_gate_inp_shexp", "F32", (2048, 1)),
    ("q36", 0, "gdn", "ffn_gate_shexp", "Q8_0", (2048, 512)),
    ("q36", 0, "gdn", "ffn_up_shexp", "Q8_0", (2048, 512)),
    ("q36", 0, "gdn", "ffn_down_shexp", "Q8_0", (512, 2048)),
    ("q36", 0, "gdn", "ffn_gate_exps", "Q4_K", (2048, 512, 256)),
    ("q36", 0, "gdn", "ffn_up_exps", "Q4_K", (2048, 512, 256)),
    ("q36", 0, "gdn", "ffn_down_exps", "Q4_K", (512, 2048, 256)),
    # Qwen3.6-35B-A3B layer 3 (full attention; all 10 have these types)
    ("q36", 3, "attn", "attn_q", "Q8_0", (2048, 8192)),
    ("q36", 3, "attn", "attn_k", "Q8_0", (2048, 512)),
    ("q36", 3, "attn", "attn_v", "Q8_0", (2048, 512)),
    ("q36", 3, "attn", "attn_output", "Q8_0", (4096, 2048)),
    ("q36", 3, "attn", "ffn_gate_inp", "F32", (2048, 256)),
    ("q36", 3, "attn", "ffn_gate_inp_shexp", "F32", (2048, 1)),
    ("q36", 3, "attn", "ffn_gate_shexp", "Q8_0", (2048, 512)),
    ("q36", 3, "attn", "ffn_up_shexp", "Q8_0", (2048, 512)),
    ("q36", 3, "attn", "ffn_down_shexp", "Q8_0", (512, 2048)),
    ("q36", 3, "attn", "ffn_gate_exps", "Q4_K", (2048, 512, 256)),
    ("q36", 3, "attn", "ffn_up_exps", "Q4_K", (2048, 512, 256)),
    ("q36", 3, "attn", "ffn_down_exps", "Q4_K", (512, 2048, 256)),
]

TOKENS = (1, 4, 256)


def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def lcm(a, b):
    return a * b // math.gcd(a, b)


def rule(model, layer, kind, tensor, types):
    """(axis, segments [(size, repeats)], granularity per segment) or None for a mirrored weight; as the fork does."""
    hp = MODELS[model]
    recr = kind == "gdn"
    ref_out = "attn_output" if not recr else "ssm_out"  # attn_output.weight, else its fallback ssm_out.weight
    if tensor in ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate"):
        axis, ref = 1, ref_out
    elif tensor in ("attn_output", "ssm_out"):
        axis, ref = 0, tensor
    elif tensor in ("ssm_alpha", "ssm_beta"):
        axis, ref = 1, "ssm_out"
    elif tensor in ("ffn_up_exps", "ffn_gate_exps"):
        axis, ref = 1, "ffn_down_exps"  # ffn_down.weight, else its fallback ffn_down_exps.weight
    elif tensor == "ffn_down_exps":
        axis, ref = 0, "ffn_down_exps"
    else:
        return None  # everything else: mirrored (shared expert, router, hyper-connections, indexer)
    blck = BLCK[types[ref]]
    key_dim = hp["d_state"] * hp["n_group"]
    head_ratio = hp["dt_rank"] // hp["n_group"]
    # segments (the qwen35/qwen35moe/qwen4exp branch of get_split_segments)
    if tensor == "attn_qkv":
        segs = [(key_dim, 2 + head_ratio)]
    elif (recr and tensor == "attn_gate") or tensor == "ssm_out":
        segs = [(key_dim, head_ratio)]
    elif tensor in ("ssm_alpha", "ssm_beta"):
        segs = [(hp["n_group"], head_ratio)]
    else:
        segs = None  # the whole axis, set below
    # granularity (get_split_granularity)
    if recr and tensor in ("attn_qkv", "attn_gate", "ssm_out", "ssm_alpha", "ssm_beta"):
        g_qkv = lcm(lcm(blck, 128), hp["d_state"])
        g = g_qkv // hp["d_state"] if tensor in ("ssm_alpha", "ssm_beta") else g_qkv
    elif not recr and tensor in ("attn_q", "attn_k", "attn_v", "attn_output"):
        n_gqa = hp["n_head"] // hp["n_head_kv"]
        n_embd_q = n_gqa * hp["head_k"]
        bp = blck
        while bp < 128 and bp * N < n_embd_q:
            bp *= 2
        g_q = lcm(n_embd_q, bp)
        g_head = g_q // hp["head_k"]
        g_kv = g_q // n_gqa
        if tensor == "attn_q":
            g = lcm(2 * n_embd_q, bp)  # Q with its gate (TAG_SPLIT_QGATE_QWEN)
        elif tensor == "attn_output":
            g = g_head * hp["head_v"]
        elif tensor == "attn_v":
            g = (g_kv // hp["head_k"]) * hp["head_v"]
        else:
            g = g_kv
    else:  # FFN
        g = lcm(blck, 128)
    return axis, segs, g, ref


def card_shares(ne_s, g):
    """Rows of one segment for each of the N cards, before the layer's rotation (which only permutes the cards)."""
    out, low = [], 0
    for j in range(N - 1):
        high = int(f32(f32(ne_s * f32(j + 1)) / f32(N)))  # ne_s * scan[j] / scan.back() in float, -ts 1,1,...
        assert high == ne_s * (j + 1) // N
        high -= high % g
        out.append(high - low)
        low = high
    out.append(ne_s - low)
    return out


def bytes_of(typ, k, m, e=1):
    bs = {"F32": 4, "F16": 2, "BF16": 2, "Q8_0": 34, "Q4_0": 18, "Q5_0": 22, "IQ4_NL": 18, "Q2_0": 18, "Q3_K": 110,
          "Q4_K": 144, "Q5_K": 176, "Q6_K": 210, "IQ4_XS": 136}[typ]
    return k // BLCK[typ] * bs * m * e


N = int(sys.argv[2]) if len(sys.argv) > 2 else 9
out_dir = sys.argv[1]
shapes, cases = [], []
for model in ("fn", "q36"):
    for layer in sorted({x[1] for x in LAYERS if x[0] == model}, reverse=(model == "fn")):
        rows = [x for x in LAYERS if x[0] == model and x[1] == layer]
        types = {x[3]: x[4] for x in rows}
        for (_, _, kind, tensor, typ, shape) in rows:
            ne0, ne1 = shape[0], shape[1]
            n_exp = shape[2] if len(shape) == 3 else 0
            op = "MUL_MAT_ID" if n_exp else "MUL_MAT"
            r = rule(model, layer, kind, tensor, types)
            if r is None:
                split, per_card, axis = "mirrored", [None] * N, None
            else:
                axis, segs, g, ref = r
                ne_axis = shape[axis]
                segs = segs or [(ne_axis, 1)]
                assert sum(s * n for s, n in segs) == ne_axis, (model, tensor, segs, ne_axis)
                per_card = [0] * N
                for s, n in segs:
                    for j, v in enumerate(card_shares(s, g)):
                        per_card[j] += v * n
                assert sum(per_card) == ne_axis
                split = f"axis {axis} ({'K' if axis == 0 else 'rows'}), granularity {g} (from {ref}'s {types[ref]})"
            tag = f"{model}.{kind}{layer}.{tensor}"
            share_txt = "/".join("-" if v is None else str(v) for v in per_card)
            nz = sorted({v for v in per_card if v}, reverse=True) if r else []
            cards_used = sum(1 for v in per_card if v) if r else N
            shapes.append((tag, op, typ, ne0, ne1, n_exp or "", split, share_txt, cards_used,
                           max(nz) if nz else "", f"{max(nz) / shape[axis]:.4f}" if nz else ""))
            variants = [("full", ne0, ne1)]
            for v in nz:
                variants.append((f"card{v}", v, ne1) if axis == 0 else (f"card{v}", ne0, v))
            for part, k, m in variants:
                for n in TOKENS:
                    cases.append((tag, part, op, typ, k, m, n, n_exp or "",
                                  MODELS[model]["n_used"] if n_exp else "",
                                  (1 if tensor in ("ffn_gate_exps", "ffn_up_exps") else 0) if n_exp else "",
                                  bytes_of(typ, k, m, n_exp or 1)))

# the weight bytes one token reads in each layer (MUL_MAT_ID: the used experts), in full and on each card, and their
# ratio: S if each product's time followed its bytes, an estimate for one token
layer_bytes = {}
for (tag, op, typ, ne0, ne1, n_exp, split, share_txt, cards_used, largest, frac) in shapes:
    model = tag.split(".")[0]
    layer = ".".join(tag.split(".")[:2])
    e = MODELS[model]["n_used"] if n_exp else 1
    full = bytes_of(typ, ne0, ne1) * e
    if split == "mirrored":
        cards = [full] * N
    elif split.startswith("axis 0"):
        cards = [bytes_of(typ, int(v), ne1) * e for v in share_txt.split("/")]
    else:
        cards = [bytes_of(typ, ne0, int(v)) * e for v in share_txt.split("/")]
    kind = "routed experts" if n_exp else ("whole on every card" if split == "mirrored" else "split dense")
    d = layer_bytes.setdefault(layer, {"full": 0, "cards": [0] * N, "kind": {}})
    d["full"] += full
    d["cards"] = [a + c for a, c in zip(d["cards"], cards)]
    d["kind"][kind] = d["kind"].get(kind, 0) + full
with open(f"{out_dir}/layer_bytes.tsv", "w") as f:
    f.write("layer\tMB a token, full\tsplit dense\trouted experts\twhole on every card\tbusiest card\t"
            "full / busiest (est. S for one token)\tMB per card, before rotation\n")
    for layer, d in layer_bytes.items():
        mb = max(d["cards"])
        k = d["kind"]
        f.write(f"{layer}\t{d['full'] / 1e6:.2f}\t{k.get('split dense', 0) / 1e6:.2f}\t"
                f"{k.get('routed experts', 0) / 1e6:.2f}\t{k.get('whole on every card', 0) / 1e6:.2f}\t{mb / 1e6:.2f}\t"
                f"{d['full'] / mb:.2f}\t{'/'.join(f'{c / 1e6:.2f}' for c in d['cards'])}\n")

# one timed case a distinct shape: products of both layers that share a type and shape share a case
uniq = {}
for (tag, part, op, typ, k, m, n, n_mats, n_used, b, wbytes) in cases:
    key = (tag.split(".")[0], op, typ, k, m, n, n_mats, n_used, b)
    if key not in uniq:
        uniq[key] = [wbytes, []]
    uniq[key][1].append(f"{tag}:{part}")

with open(f"{out_dir}/shapes.tsv", "w") as f:
    f.write("product\top\ttype\tne0 (K)\tne1 (rows)\texperts\tsplit\tper card, before rotation\tcards with work"
            "\tlargest share\tlargest share / full\n")
    for r in shapes:
        f.write("\t".join(map(str, r)) + "\n")
with open(f"{out_dir}/cases.tsv", "w") as f:
    f.write("model\top\ttype\tk\tm\tn\tn_mats\tn_used\tb\tweight_bytes\tproducts (product:part)\n")
    for key, (wbytes, prods) in uniq.items():
        f.write("\t".join(map(str, key)) + f"\t{wbytes}\t{' '.join(prods)}\n")
# the C++ list for make_test_cases_ninth() in tests/test-backend-ops.cpp
with open(f"{out_dir}/cases.inc", "w") as f:
    for (model, op, typ, k, m, n, n_mats, n_used, b) in uniq:
        t = "GGML_TYPE_" + typ
        if op == "MUL_MAT":
            f.write(f'    ninth("{model}", {t}, {k}, {m}, {n});\n')
        else:
            f.write(f'    ninth_id("{model}", {t}, {k}, {m}, {n}, {n_mats}, {n_used}, {"true" if b else "false"});\n')
print(f"{len(shapes)} products, {len(cases)} product cases, {len(uniq)} distinct timed cases")
