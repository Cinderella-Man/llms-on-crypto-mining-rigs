#!/usr/bin/env python3
"""R279 (Q2003): ms a decode step by context on Ornith's agent check, per run, and the arm's class against the base.

    python3 -I decode_steps.py TURNS_CSV ARM_RUNS BASE_RUNS > decode_steps.md
    e.g. python3 -I decode_steps.py res/turns.csv new,new2 ref,ref2

TURNS_CSV is the agent check's res/turns.csv (one row a request: arm, attempt, cache_n, prompt_n, predicted_n,
predicted_ms). C854's decode_by_context.py (docs/data/2026-11-18_c854b_p106_check/run/decode_by_context.py, as C1118
used it) for four runs in one file: each first-attempt request with generated tokens goes in the bucket of its middle
context (the context it started at, cache_n + prompt_n, plus half the tokens it generated); Ornith has no draft model,
so a decode step is one generated token. Per run and bucket: requests, tokens, decode s and ms a step; then each run's
ms a step at the same mix of contexts (each bucket's ms weighted by the tokens all four runs generated there, over the
buckets every run decoded in), so runs whose replies were longer or sat deeper in the context compare on the same
depths. The class by the release check's rule, per bucket and at the mix: a gain or a loss only where the difference of
the two arms' means is beyond the larger of their spreads (max minus min), else negligible; better lower. Standard
library only.
"""
import csv
import sys

BUCKETS = [(0, 3000), (3000, 4500), (4500, 6000), (6000, 8000), (8000, 10 ** 9)]


def label(lo, hi):
    return f"under {hi:,}" if lo == 0 else f"{lo:,} and over" if hi == 10 ** 9 else f"{lo:,} to {hi:,}"


def klass(a, b):
    am, bm = sum(a) / len(a), sum(b) / len(b)
    sp = max(max(a) - min(a), max(b) - min(b))
    d = am - bm
    c = "negligible" if abs(d) <= sp else ("gain" if d < 0 else "loss")
    return d, d / bm * 100 if bm else 0.0, sp, c


turns, arm, base = sys.argv[1], sys.argv[2].split(","), sys.argv[3].split(",")
runs = arm + base
b = {r: [[0, 0, 0.0] for _ in BUCKETS] for r in runs}  # requests, tokens, decode ms
for r in csv.DictReader(open(turns)):
    if r["arm"] not in b or r["attempt"] != "1" or not r["prompt_n"] or not r["predicted_n"]:
        continue
    n = int(r["predicted_n"])
    if n == 0 or not r["predicted_ms"]:
        continue
    mid = int(r["cache_n"]) + int(r["prompt_n"]) + n / 2
    i = next(j for j, (lo, hi) in enumerate(BUCKETS) if lo <= mid < hi)
    x = b[r["arm"]][i]
    x[0] += 1
    x[1] += n
    x[2] += float(r["predicted_ms"])

print("| run | middle context, tokens | requests | tokens generated | decode s | tok/s | ms a step |")
print("|---|---|---:|---:|---:|---:|---:|")
for run in runs:
    for (lo, hi), (q, n, ms) in zip(BUCKETS, b[run]):
        if q:
            print(f"| {run} | {label(lo, hi)} | {q} | {n} | {ms / 1000:.1f} | {n / ms * 1000:.2f} | {ms / n:.2f} |")
    q, n, ms = (sum(x[i] for x in b[run]) for i in range(3))
    print(f"| {run} | **all** | {q} | {n} | {ms / 1000:.1f} | **{n / ms * 1000:.2f}** | {ms / n:.2f} |")

shared = [i for i in range(len(BUCKETS)) if all(b[run][i][1] for run in runs)]
w = {i: sum(b[run][i][1] for run in runs) for i in shared}
tot = sum(w.values())
mix = {run: sum(w[i] / tot * b[run][i][2] / b[run][i][1] for i in shared) for run in runs}
allm = {run: sum(x[2] for x in b[run]) / sum(x[1] for x in b[run]) for run in runs}
print()
print(f"At the same mix of contexts (the {len(shared)} buckets every run decoded in, weighted by the {tot:,} tokens "
      "all runs generated there: " + ", ".join(f"{label(*BUCKETS[i])} {w[i] / tot * 100:.1f} %" for i in shared) + ").")
print()
print(f"| measure, ms a step | {', '.join(arm)} | {', '.join(base)} | {arm[0]} − {base[0]} | spread | class |")
print("|---|---|---|---:|---:|---|")
rows = [("at the same mix of contexts", mix), ("every request (each run's own mix)", allm)]
for i, (lo, hi) in enumerate(BUCKETS):
    if all(b[run][i][1] for run in runs):
        rows.append((f"middle context {label(lo, hi)}", {run: b[run][i][2] / b[run][i][1] for run in runs}))
for name, v in rows:
    d, pct, sp, c = klass([v[r] for r in arm], [v[r] for r in base])
    print(f"| {name} | {', '.join(f'{v[r]:.2f}' for r in arm)} | {', '.join(f'{v[r]:.2f}' for r in base)} | "
          f"{d:+.2f} ({pct:+.2f} %) | {sp:.2f} | {c} |")
