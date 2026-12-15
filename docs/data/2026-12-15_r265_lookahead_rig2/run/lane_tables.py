#!/usr/bin/env python3
"""R265: the deep lane's requests and step parts, the lookahead (la: floor 0.2, la0: floor 0) against the preset (pre).

  python3 -I lane_tables.py --out OUT --steps STEPS_TSV [--arms pre,la,la0] > compare.md

OUT is the deep lane's results folder (requests.csv; <load>.jsonl with each request's whole `timings`, or
lookahead.tsv); STEPS_TSV is
la_steps.py's table of the host-profiled loads (load names h<arm><n>). Requests: d<depth>p1 (the prompt, first
greedy reply), d<depth>p2 (the same again), d<depth>s (the preset's sampler); 256 tokens each.

1. Per load and request: steps (tokens minus accepted drafts), ms a step, ms a token, the second windows guessed, held
   and dropped (the server's lookahead_n, _held, _dropped), and whether the token ids equal the first
   unprofiled preset load's.
2. Per request, each lookahead arm against pre on ms a token over the two unprofiled loads of each (pre1, pre2;
   la1, la2; la01, la02): the class by the project's rule (gain or loss when the difference of the means passes the
   larger of the two arms' ranges, else negligible).
3. From the step traces: per arm and request, the plain, held and dropped steps' parts (ms), the second window's
   cost (a guessed step's call minus a plain step's call, same load), the drafting share of a step, and a miss's
   cost (a dropped step minus a plain step) and a held guess's (a held step minus a plain step), each per load.
Standard library only.
"""
import argparse
import csv
import json
import os
import re
import statistics

NAMES = ["d0p1", "d0p2", "d0s", "d4096p1", "d4096p2", "d4096s"]


def req_name(r):
    if r["kind"] == "decode":
        return f"d{r['depth']}p{r['pass']}"
    if r["kind"] == "sample":
        return f"d{r['depth']}s"
    return None


def timings(out, load):
    """the request's lookahead counts: from <load>.jsonl (the lane's own records), else from lookahead.tsv (the
    published extract of them: load, request, lookahead_n, lookahead_held, lookahead_dropped, draft_steps)."""
    p = os.path.join(out, f"{load}.jsonl")
    res = {}
    if not os.path.exists(p):
        t = os.path.join(out, "lookahead.tsv")
        if os.path.exists(t):
            for r in csv.DictReader(open(t), delimiter="\t"):
                if r["load"] == load:
                    res[r["request"]] = {k: int(v) for k, v in r.items() if k not in ("load", "request") and v != ""}
        return res
    for line in open(p):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        if o.get("kind") in ("decode", "sample") and o.get("load") == load:
            n = f"d{o['depth']}p{o['pass']}" if o["kind"] == "decode" else f"d{o['depth']}s"
            res[n] = o.get("timings") or {}
    return res


def cls(a, b):
    d = statistics.mean(a) - statistics.mean(b)
    sp = max(max(a) - min(a), max(b) - min(b))
    return d, sp, ("negligible" if abs(d) <= sp else ("gain" if d < 0 else "loss"))


def arm_of(load):
    m = re.match(r"^[hg]?(pre|la0|la5|la)\d*$", load)
    if not m:
        return None
    base = m.group(1)
    # la01/la02 and la51/la52 are the floor arms' unprofiled loads
    if load.startswith(("la0", "hla0", "gla0")):
        return "la0"
    if load.startswith(("la5", "hla5", "gla5")):
        return "la5"
    return base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", required=True)
    ap.add_argument("--arms", default="pre,la,la0")
    a = ap.parse_args()
    arms = a.arms.split(",")
    reqs = {}
    for r in csv.DictReader(open(os.path.join(a.out, "requests.csv"))):
        n = req_name(r)
        if n and r["load"] != "warm":
            reqs[(r["load"], n)] = r
    loads = []
    for (l, _n) in reqs:
        if l not in loads:
            loads.append(l)
    tim = {l: timings(a.out, l) for l in loads}
    ref_load = next((l for l in loads if arm_of(l) == "pre" and not l.startswith(("h", "g"))), "pre1")
    ref = {n: reqs.get((ref_load, n), {}).get("ids_md5") for n in NAMES}

    print("## 1. Requests, per load\n")
    print(f"| load | request | tokens | steps | ms a step | ms a token | guessed | held | dropped | token ids as {ref_load} |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|")
    mtok, mstep = {}, {}
    for l in loads:
        for n in NAMES:
            r = reqs.get((l, n))
            if not r:
                continue
            gen_n, gen_ms, acc = int(r["gen_n"]), float(r["gen_ms"]), int(r["draft_accepted"] or 0)
            steps = gen_n - acc
            t = tim[l].get(n, {})
            mtok[(l, n)] = gen_ms / gen_n
            mstep[(l, n)] = gen_ms / steps
            same = "yes" if r["ids_md5"] == ref[n] else ("—" if r["kind"] == "sample" else "no")
            if r["kind"] == "sample":
                same = "yes" if r["ids_md5"] == ref[n] else "no (sampled)"
            print(f"| {l} | {n} | {gen_n} | {steps} | {gen_ms / steps:.2f} | {gen_ms / gen_n:.3f} | "
                  f"{t.get('lookahead_n', '')} | {t.get('lookahead_held', '')} | {t.get('lookahead_dropped', '')} | {same} |")

    print("\n## 2. Ms a token, each lookahead arm against the preset (unprofiled loads)\n")
    unprof = {arm: [l for l in loads if arm_of(l) == arm and not l.startswith(("h", "g"))] for arm in arms}
    print("| request | arm | its loads | pre's loads | diff ms | diff % | spread | class |")
    print("|---|---|---|---|---:|---:|---:|---|")
    for n in NAMES:
        b = [mtok[(l, n)] for l in unprof.get("pre", []) if (l, n) in mtok]
        for arm in arms[1:]:
            v = [mtok[(l, n)] for l in unprof.get(arm, []) if (l, n) in mtok]
            if len(v) < 2 or len(b) < 2:
                continue
            d, sp, c = cls(v, b)
            print(f"| {n} | {arm} | {', '.join(f'{x:.3f}' for x in v)} | {', '.join(f'{x:.3f}' for x in b)} | "
                  f"{d:+.3f} | {d / statistics.mean(b) * 100:+.1f} % | {sp:.3f} | {c} |")

    print("\n## 3. The step's parts from the step traces (host-profiled loads), ms\n")
    st = list(csv.DictReader(open(a.steps), delimiter="\t"))
    by = {(r["load"], r["request"], r["kind"]): r for r in st}
    print("| load | request | kind | steps | tokens a step | step | draft | call | catch-up | accept | other |")
    print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in st:
        if r["kind"] == "all" and any((r["load"], r["request"], k) in by for k in ("held", "dropped")):
            pass
        print(f"| {r['load']} | {r['request']} | {r['kind']} | {r['steps']} | {float(r['tokens_per_step']):.2f} | "
              + " | ".join(f"{float(r[p]):.2f}" for p in ("step", "draft", "call", "catchup", "accept", "other")) + " |")

    print("\n### 3a. Derived per load: the second window, the drafting share, a miss and a held guess (ms)\n")
    print("| load | request | guessed call − plain call | held step − plain step | dropped step − plain step "
          "| draft share of a step (all steps) | restore and rollback: dropped accept − plain accept |")
    print("|---|---|---:|---:|---:|---:|---:|")
    tl = sorted({r["load"] for r in st})
    for l in tl:
        for n in NAMES:
            p, h, d, al = (by.get((l, n, k)) for k in ("plain", "held", "dropped", "all"))
            if not al:
                continue
            f = lambda x, k: float(x[k]) if x else None
            g = [x for x in (h, d) if x]
            if g and p:
                gs = sum(int(x["steps"]) for x in g)
                gcall = sum(float(x["call"]) * int(x["steps"]) for x in g) / gs
                c1 = f"{gcall - f(p, 'call'):+.2f}"
            else:
                c1 = ""
            c2 = f"{f(h, 'step') - f(p, 'step'):+.2f}" if h and p else ""
            c3 = f"{f(d, 'step') - f(p, 'step'):+.2f}" if d and p else ""
            c5 = f"{f(d, 'accept') - f(p, 'accept'):+.2f}" if d and p else ""
            c4 = f"{f(al, 'draft') / f(al, 'step') * 100:.1f} % ({f(al, 'draft'):.2f} of {f(al, 'step'):.2f})"
            print(f"| {l} | {n} | {c1} | {c2} | {c3} | {c4} | {c5} |")


if __name__ == "__main__":
    main()
