"""Count the tensors of a llama-quantize log by their type in the output file: tensors, and MiB before and after.
    python3 -I tensor_types.py <quantize.log> > tensor_types.tsv"""
import re
import sys

rows = {}
pat = re.compile(r"\]\s+(\S+)\s+- \[.*?\], type =\s+(\w+),\s+(?:converting to\s+(\w+)\s+)?size =\s+([\d.]+) MiB(?: ->\s+([\d.]+) MiB)?")
for line in open(sys.argv[1], encoding="utf-8", errors="replace"):
    m = pat.search(line)
    if not m:
        continue
    name, src, dst, before, after = m.groups()
    out = dst or src
    r = rows.setdefault((src, out), [0, 0.0, 0.0])
    r[0] += 1
    r[1] += float(before)
    r[2] += float(after or before)
print("source_type\toutput_type\ttensors\tMiB_before\tMiB_after")
for (src, out), (n, b, a) in sorted(rows.items(), key=lambda kv: -kv[1][2]):
    print(f"{src}\t{out}\t{n}\t{b:.2f}\t{a:.2f}")
t = [sum(v[i] for v in rows.values()) for i in range(3)]
print(f"all\tall\t{t[0]}\t{t[1]:.2f}\t{t[2]:.2f}")
