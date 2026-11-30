#!/usr/bin/env python3
"""Q996's S from the rig's timings of test_ninth: per product and per layer, at 1, 4 and 256 tokens.

Reads perf.tsv (tbo_sql.py's TSV of the rig's `test-backend-ops perf` SQL), and this folder's shapes.tsv and
cases.tsv. Per product: the time of one run in full and at each card's share. Per layer and token count:
  full  = the sum of its products' full times (one card running the whole layer);
  card j = the sum over its products of the time at card j's share (0 where card j gets none), mirrored products in
           full on every card; the busiest card sets the layer's time, since each layer ends in an all-reduce;
  S     = full / busiest card.
Writes products.tsv and layers.tsv to the output folder and prints layers.tsv.

Usage: python3 -I s_table.py <perf.tsv> <folder with shapes.tsv and cases.tsv> <output folder>
"""
import csv
import sys

perf_path, data_dir, out_dir = sys.argv[1:4]
TOKENS = (1, 4, 256)


def key_of(model, typ, k, m, n, n_mats, n_used, b):
    return (model, typ.lower(), int(k), int(m), int(n), int(n_mats or 0), int(n_used or 0), int(b or 0))


# the rig's times, by case
times = {}
for r in csv.DictReader(open(perf_path), delimiter="\t"):
    if r["test_mode"] != "perf" or r["supported"] != "1":
        continue
    p = dict(kv.split("=", 1) for kv in r["op_params"].split(","))
    if "ninth" not in p:
        continue
    times[key_of(p["ninth"], p["type_a"], p["k"], p["m"], p["n"], p.get("n_mats"), p.get("n_used"),
                 p.get("b"))] = float(r["time_us"])

# each product's case at each part (full, card<rows>)
part_case = {}
for r in csv.DictReader(open(f"{data_dir}/cases.tsv"), delimiter="\t"):
    key = key_of(r["model"], r["type"], r["k"], r["m"], r["n"], r["n_mats"], r["n_used"], r["b"])
    for pp in r["products (product:part)"].split():
        prod, part = pp.split(":")
        part_case[(prod, part, int(r["n"]))] = key

shapes = list(csv.DictReader(open(f"{data_dir}/shapes.tsv"), delimiter="\t"))
missing = set()


def t(prod, part, n):
    key = part_case[(prod, part, n)]
    if key not in times:
        missing.add(key)
        return float("nan")
    return times[key]


prod_rows, layers = [], {}
for s in shapes:
    prod = s["product"]
    layer = ".".join(prod.split(".")[:2])  # model.<kind><layer>
    shares = s["per card, before rotation"].split("/")
    for n in TOKENS:
        full = t(prod, "full", n)
        if s["split"] == "mirrored":
            per_card = [full] * len(shares)
        else:
            per_card = [t(prod, f"card{v}", n) if v != "0" else 0.0 for v in shares]
        busiest = max(per_card)
        prod_rows.append((prod, n, s["split"].split(",")[0], s["per card, before rotation"], f"{full:.2f}",
                          f"{busiest:.2f}", f"{full / busiest:.2f}" if busiest > 0 else ""))
        acc = layers.setdefault((layer, n), [0.0, [0.0] * len(shares)])
        acc[0] += full
        acc[1] = [a + c for a, c in zip(acc[1], per_card)]

with open(f"{out_dir}/products.tsv", "w") as f:
    f.write("product\ttokens\tsplit\trows per card\tfull us\tbusiest card us\tfull / busiest\n")
    for r in prod_rows:
        f.write("\t".join(map(str, r)) + "\n")
with open(f"{out_dir}/layers.tsv", "w") as f:
    f.write("layer\ttokens\tfull us\tbusiest card us\tS = full / busiest\tcards (us, before rotation)\n")
    for (layer, n), (full, cards) in layers.items():
        busiest = max(cards)
        f.write(f"{layer}\t{n}\t{full:.2f}\t{busiest:.2f}\t{full / busiest:.2f}\t"
                f"{'/'.join(f'{c:.1f}' for c in cards)}\n")
print(open(f"{out_dir}/layers.tsv").read(), end="")
if missing:
    print(f"{len(missing)} cases have no time in {perf_path}", file=sys.stderr)
