#!/usr/bin/env python3
"""diverge.py: where two deep-lane loads' replies part (R242: gmix-q2 with GGML_CUDA_MMQ_IQ1_M on against off).

  python3 -I diverge.py A=<load A>.jsonl B=<load B>.jsonl > diverge.md

Each jsonl is a load's request log (bench/deep_lane, deep_client.py: one object per request with its reply's token ids
in "ids"). For every decode and sample request (by depth and pass): both replies' lengths, the tokens they share from
the start, and the first differing token's position (0-based) with each load's token there. Standard library only."""
import json
import sys

loads = []
for a in sys.argv[1:3]:
    name, _, path = a.partition("=")
    d = {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("kind") in ("decode", "sample") and "ids" in r:
                d[(int(r["depth"]), str(r["pass"]))] = r["ids"]
    loads.append((name, d))
(na, da), (nb, db) = loads
print(f"| depth | pass | `{na}` tokens | `{nb}` tokens | shared from the start | first difference (`{na}`, `{nb}`) |")
print("|---:|---|---:|---:|---:|---|")
for k in sorted(set(da) | set(db)):
    a, b = da.get(k, []), db.get(k, [])
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    diff = "none" if a == b else (f"token {n}: {a[n] if n < len(a) else 'end'}, {b[n] if n < len(b) else 'end'}")
    print(f"| {k[0]} | {k[1]} | {len(a)} | {len(b)} | {n} | {diff} |")
