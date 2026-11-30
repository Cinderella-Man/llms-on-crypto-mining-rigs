#!/usr/bin/env python3
"""R247 (Q1935): ms a decode step by context on the agent check, in the band where _MIN_RATIO 0.45 and 0.5 differ,
and each arm's class there against the base by the release check's rule.

    python3 -I steps_ratio.py STEPS_MD CLASS_TSV ARM=RUN,RUN BASE=RUN,RUN RUN=SERVER_LOG=TURNS_CSV ...

R203's flash_steps.py (docs/data/2026-11-18_r203_ornith_offsets/run/flash_steps.py: each request of a run in the bucket
of its middle context, the context it started at plus half the tokens it generated; decode steps from the draft's
accepted tokens and mean length, steps = accepted / (mean length - 1)) with its buckets cut where a four-token verify
pass changes kernel. A call's cache view grows in steps of 256 cells and the per-token sparse kernel takes a four-token
verify from the first view at or above _MIN_RATIO x 2,051 kept cells x 4 tokens: 3,840 cells at 0.45, 4,352 at 0.5.
Under 3,585 cells both ratios run the dense kernels, from 4,353 both run the sparse kernel, and the band between is
where only 0.45 runs it (Q1935's "turns whose context ends between 3,585 and 4,352 cells"). A request that crosses a
cut counts in one bucket. TURNS_CSV is a run's turns.csv or the collected res/turns.csv, whose rows of that run (its arm
column) are read.

Writes STEPS_MD (per run and bucket: requests, tokens, decode s, tok/s, acceptance, tokens a step, ms a step) and
CLASS_TSV (per bucket: the arm's runs and the base's runs by value, the means, each arm's spread, the difference and
the class: a gain or a loss only where the difference of the means is beyond the larger of the two spreads,
bench/agent_check/class_arms.py's rule; ms a step is better lower). A bucket missing from a run is left out of the
class. Run from the repository root. Standard library only.
"""
import csv
import importlib.util
import sys

spec = importlib.util.spec_from_file_location("flash_steps", "docs/data/2026-11-18_r203_ornith_offsets/run/flash_steps.py")
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
BUCKETS = [(0, 3585), (3585, 4353), (4353, 8000), (8000, 16000), (16000, 10 ** 9)]


def contexts(turns, run):
    """flash_steps.contexts over the rows of one run: TURNS_CSV may hold every run's rows (the collected res/turns.csv,
    whose arm column names the run) or one run's."""
    out = {}
    for t in csv.DictReader(open(turns)):
        if t.get("arm", run) != run or not t.get("prompt_n") or not t.get("predicted_n"):
            continue
        out.setdefault((int(t["prompt_n"]), int(t["predicted_n"])), []).append(int(t["prompt_n"]) + int(t["cache_n"]))
    return out


def label(lo, hi):
    if (lo, hi) == (0, 10 ** 9):
        return "all"
    return f"{lo:,} to {hi - 1:,}" if hi < 10 ** 9 else f"{lo:,} and up"


def main(args):
    steps_md, class_tsv = args[0], args[1]
    groups = [a.split("=", 1) for a in args[2:4]]
    groups = [(name, runs.split(",")) for name, runs in groups]
    table, ms = [], {}
    for spec in args[4:]:
        run, log, turns = spec.split("=", 2)
        ctx = contexts(turns, run)
        rows, unjoined = [], 0
        for r in fs.requests(log):
            c = ctx.get((r["prompt_n"], r["n"]))
            if not c:
                unjoined += 1
                continue
            rows.append((c.pop(0) + r["n"] // 2, r))
        for lo, hi in BUCKETS + [(0, 10 ** 9)]:
            sel = [r for c, r in rows if lo <= c < hi]
            if not sel:
                continue
            n = sum(r["n"] for r in sel)
            t = sum(r["eval_ms"] for r in sel)
            acc = sum(r.get("acc", 0) for r in sel)
            dr = sum(r.get("drafted", 0) for r in sel)
            steps = sum(r["acc"] / (r["mean_len"] - 1) for r in sel if r.get("mean_len", 1) > 1)
            if steps:
                ms[(run, label(lo, hi))] = (t / steps, len(sel))
            table.append(f"| {run} | {label(lo, hi)} | {len(sel)} | {n} | {t / 1000:.1f} | {n / t * 1000:.2f} | "
                         f"{acc / dr if dr else 0:.3f} | {n / steps if steps else 0:.2f} | {t / steps if steps else 0:.2f} |")
        if unjoined:
            table.append(f"| {run} | not joined to a turn | {unjoined} | | | | | | |")
    with open(steps_md, "w") as f:
        f.write("| run | context at the request's middle | requests | tokens | decode s | tok/s | acceptance "
                "| tokens a step | ms a step |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n")
        f.write("\n".join(table) + "\n")
    (arm, aruns), (base, bruns) = groups
    with open(class_tsv, "w") as f:
        f.write("measure\tarm\tbase\tarm_runs\tbase_runs\tarm_requests\tbase_requests\tarm_mean\tbase_mean"
                "\tarm_spread\tbase_spread\tdiff\tdiff_pct\tclass\n")
        for lo, hi in [(0, 10 ** 9)] + BUCKETS:
            b = label(lo, hi)
            if not all((r, b) in ms for r in aruns + bruns):
                continue
            av = [ms[(r, b)][0] for r in aruns]
            bv = [ms[(r, b)][0] for r in bruns]
            am, bm = sum(av) / len(av), sum(bv) / len(bv)
            sa, sb = max(av) - min(av), max(bv) - min(bv)
            d = am - bm
            cls = "negligible" if abs(d) <= max(sa, sb) else ("gain" if d < 0 else "loss")
            f.write(f"ms a decode step, middle context {b} cells\t{arm}\t{base}\t"
                    f"{' '.join(f'{v:.2f}' for v in av)}\t{' '.join(f'{v:.2f}' for v in bv)}\t"
                    f"{' '.join(str(ms[(r, b)][1]) for r in aruns)}\t{' '.join(str(ms[(r, b)][1]) for r in bruns)}\t"
                    f"{am:.3f}\t{bm:.3f}\t{sa:.2f}\t{sb:.2f}\t{d:.3f}\t{d / bm * 100:+.1f} %\t{cls}\n")


if __name__ == "__main__":
    main(sys.argv[1:])
