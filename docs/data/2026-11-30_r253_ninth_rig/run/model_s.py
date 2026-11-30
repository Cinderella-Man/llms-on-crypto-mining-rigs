#!/usr/bin/env python3
"""Q996's S for a whole token, and row C1223's estimate, from the rig's timings of test_ninth (R253, 2026-11-30).

Reads perf.tsv (run/tbo_sql.py's TSV of the rig's SQL) and the bench folder's shapes.tsv and cases.tsv, with the same
case lookup as the bench's s_table.py. Two tables:

1. model.tsv: one token's weight products over all layers, per model and token count: the whole layers on one card
   (sum of full times) against the sum over layers of each layer's busiest card at a ninth (each layer ends in an
   all-reduce, so its busiest card sets it). Layer counts: Qwen3.6-35B-A3B 30 GDN + 10 attention layers (every
   layer of a kind has the same types and shapes, so its sums are the measured layers' times x the count);
   Flash-Next 36 GDN + 12 attention layers, times taken from layers 25 and 19 (its types vary by layer: an estimate).
2. offset.tsv: row C1223's idea. A layer's split products all rotate by the same count, so in an attention layer
   the cards with the attention shares can also hold the expert shares. For each layer, the busiest card when the
   routed experts' per-card pattern is shifted by o cards against the rest (o = 0 is today's rule), and the best o.

  python3 -I model_s.py <perf.tsv> <bench folder> <output folder>
"""
import csv
import sys

perf_path, data_dir, out_dir = sys.argv[1:4]
TOKENS = (1, 4, 256)
COUNTS = {"q36.gdn0": 30, "q36.attn3": 10, "fn.gdn25": 36, "fn.attn19": 12}


def key_of(model, typ, k, m, n, n_mats, n_used, b):
    return (model, typ.lower(), int(k), int(m), int(n), int(n_mats or 0), int(n_used or 0), int(b or 0))


times = {}
for r in csv.DictReader(open(perf_path), delimiter="\t"):
    if r["test_mode"] != "perf" or r["supported"] != "1":
        continue
    p = dict(kv.split("=", 1) for kv in r["op_params"].split(","))
    if "ninth" in p:
        times[key_of(p["ninth"], p["type_a"], p["k"], p["m"], p["n"], p.get("n_mats"), p.get("n_used"),
                     p.get("b"))] = float(r["time_us"])
part_case = {}
for r in csv.DictReader(open(f"{data_dir}/cases.tsv"), delimiter="\t"):
    key = key_of(r["model"], r["type"], r["k"], r["m"], r["n"], r["n_mats"], r["n_used"], r["b"])
    for pp in r["products (product:part)"].split():
        prod, part = pp.split(":")
        part_case[(prod, part, int(r["n"]))] = key


def t(prod, part, n):
    return times[part_case[(prod, part, n)]]


# per layer and token count: full sum, and per-card vectors of the routed experts and of everything else
layers = {}
for s in csv.DictReader(open(f"{data_dir}/shapes.tsv"), delimiter="\t"):
    prod = s["product"]
    layer = ".".join(prod.split(".")[:2])
    shares = s["per card, before rotation"].split("/")
    for n in TOKENS:
        full = t(prod, "full", n)
        if s["split"] == "mirrored":
            per_card = [full] * len(shares)
        else:
            per_card = [t(prod, f"card{v}", n) if v != "0" else 0.0 for v in shares]
        acc = layers.setdefault((layer, n), {"full": 0.0, "exp": [0.0] * len(shares), "rest": [0.0] * len(shares)})
        acc["full"] += full
        part = "exp" if prod.endswith("_exps") else "rest"
        acc[part] = [a + c for a, c in zip(acc[part], per_card)]


def busiest(acc, o):
    nc = len(acc["rest"])
    return max(acc["rest"][j] + acc["exp"][(j + o) % nc] for j in range(nc))


with open(f"{out_dir}/offset.tsv", "w") as f:
    f.write("layer\ttokens\tfull us\tbusiest card us, today (o=0)\tS today\tbest o\tbusiest card us, best o\t"
            "S, best o\tbusiest card us for o = 0..8\n")
    best_busy = {}
    for (layer, n), acc in layers.items():
        nc = len(acc["rest"])
        b = [busiest(acc, o) for o in range(nc)]
        o_best = min(range(nc), key=lambda o: (b[o], o))
        best_busy[(layer, n)] = b[o_best]
        f.write(f"{layer}\t{n}\t{acc['full']:.2f}\t{b[0]:.2f}\t{acc['full'] / b[0]:.2f}\t{o_best}\t"
                f"{b[o_best]:.2f}\t{acc['full'] / b[o_best]:.2f}\t{'/'.join(f'{x:.1f}' for x in b)}\n")

with open(f"{out_dir}/model.tsv", "w") as f:
    f.write("model\ttokens\tlayers\twhole layers on one card, ms\tbusiest cards at a ninth, ms\tS\t"
            "busiest cards with C1223's best offset, ms\tS with C1223\n")
    for model, name in (("q36", "Qwen3.6-35B-A3B Q4_K_M"), ("fn", "Flash-Next (Swift GSQ-RCO Q2_0), est.")):
        for n in TOKENS:
            lay = [k for k in COUNTS if k.startswith(model + ".")]
            full = sum(COUNTS[k] * layers[(k, n)]["full"] for k in lay) / 1000
            bus = sum(COUNTS[k] * busiest(layers[(k, n)], 0) for k in lay) / 1000
            off = sum(COUNTS[k] * best_busy[(k, n)] for k in lay) / 1000
            nl = " + ".join(f"{COUNTS[k]} {k.split('.')[1].rstrip('0123456789')}" for k in lay)
            f.write(f"{name}\t{n}\t{nl}\t{full:.2f}\t{bus:.2f}\t{full / bus:.2f}\t{off:.2f}\t{full / off:.2f}\n")
print(open(f"{out_dir}/model.tsv").read() + "\n" + open(f"{out_dir}/offset.tsv").read(), end="")
