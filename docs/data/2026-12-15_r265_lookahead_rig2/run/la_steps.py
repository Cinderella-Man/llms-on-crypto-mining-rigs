#!/usr/bin/env python3
"""R265: every decode step of the deep lane's step traces split by kind and by part.

  python3 -I la_steps.py --out OUT [--names d0p1,d0p2,d0s,d4096p1,d4096p2,d4096s] [--skip 3] > steps.tsv

OUT is the deep lane's results folder (st-<load>.jsonl from LLAMA_STEP_TRACE, or the same gzipped). Each trace is cut at pauses of 3 s or
more into requests (the lane leaves PAUSE=4 idle seconds before each); the pieces with 20 or more drafted steps are the
generation requests, in the order of --names. The first --skip drafted steps of a request are left out (the graphs'
first calls).

A step's kind, from the trace's counts (n.tok: tokens verified, n.acc: drafts accepted):
  plain    tok <= 4: the window's three drafts (with LLAMA_SPEC_LOOKAHEAD: no guess this step)
  held     tok >= 5 and acc >= 4: a guessed second window verified in the same call, and the guess held
  dropped  tok >= 5 and acc <= 3: the guess missed; the stored state was restored
Its parts, ms, from the server's marks: step s.upd .. s.upd.end; draft s.drf .. s.drf.end (the drafting passes, with
the prepared verify pass when there is one); call s.dec .. s.dec.end (the verify call, through every card, with its
sync); catchup s.cu.in .. s.cu.end (the draft reads the accepted tokens); accept s.acc .. s.upd.end (sampling, the
accept, the restore of a missed guess and the rollback); other the rest. Prints one row per load, request and kind:
the step count, the mean of each part, and the tokens a step (acc + 1). Standard library only.
"""
import argparse
import gzip
import json
import os
import re
import statistics
import sys

PARTS = ["step", "draft", "call", "catchup", "accept", "other"]


def pieces(path, gap_ms=3000.0):
    out, cur, last = [], [], None
    with (gzip.open(path, "rt") if path.endswith(".gz") else open(path)) as f:
        for line in f:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            t = o.get("t", [])
            if not t:
                continue
            if last is not None and t[0][1] - last > gap_ms:
                out.append(cur)
                cur = []
            cur.append(o)
            last = t[-1][1]
    if cur:
        out.append(cur)
    return out


def first(t, name, after=None):
    for m, v in t:
        if m == name and (after is None or v >= after):
            return v
    return None


def last(t, name):
    v = None
    for m, x in t:
        if m == name:
            v = x
    return v


def parts(o):
    t = o["t"]
    s0, s1 = first(t, "s.upd"), last(t, "s.upd.end")
    if s0 is None or s1 is None:
        return None
    d0, d1 = first(t, "s.drf"), last(t, "s.drf.end")
    c0, c1 = first(t, "s.dec"), last(t, "s.dec.end")
    u0, u1 = first(t, "s.cu.in"), last(t, "s.cu.end")
    a0 = first(t, "s.acc")
    r = {"step": s1 - s0,
         "draft": (d1 - d0) if d0 is not None and d1 is not None else 0.0,
         "call": (c1 - c0) if c0 is not None and c1 is not None else 0.0,
         "catchup": (u1 - u0) if u0 is not None and u1 is not None else 0.0,
         "accept": (s1 - a0) if a0 is not None else 0.0}
    r["other"] = r["step"] - r["draft"] - r["call"] - r["catchup"] - r["accept"]
    return r


def kind(n):
    tok, acc = n.get("tok", 0), n.get("acc", 0)
    if tok <= 4:
        return "plain"
    return "held" if acc >= 4 else "dropped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--names", default="d0p1,d0p2,d0s,d4096p1,d4096p2,d4096s")
    ap.add_argument("--skip", type=int, default=3)
    ap.add_argument("--min-steps", type=int, default=20)
    a = ap.parse_args()
    names = a.names.split(",")
    files = {re.sub(r"^st-|\.jsonl(\.gz)?$", "", f): f for f in os.listdir(a.out) if re.match(r"st-.*\.jsonl(\.gz)?$", f)}
    loads = sorted(files)
    print("\t".join(["load", "request", "kind", "steps", "tokens_per_step"] + PARTS))
    for load in loads:
        ps = [p for p in pieces(os.path.join(a.out, files[load]))
              if sum(1 for o in p if o.get("n", {}).get("drf", 0) > 0) >= a.min_steps]
        if len(ps) != len(names):
            print(f"{load}: {len(ps)} generation pieces, {len(names)} names", file=sys.stderr)
        for name, p in zip(names, ps):
            steps = [o for o in p if o.get("n", {}).get("drf", 0) > 0][a.skip:]
            by = {}
            for o in steps:
                r = parts(o)
                if r is None:
                    continue
                by.setdefault(kind(o["n"]), []).append((o["n"].get("acc", 0) + 1, r))
            for k in ("plain", "held", "dropped", "all"):
                rows = [x for kk in ("plain", "held", "dropped") for x in by.get(kk, [])] if k == "all" else by.get(k, [])
                if not rows:
                    continue
                vals = [f"{statistics.mean(r[p] for _, r in rows):.3f}" for p in PARTS]
                tps = statistics.mean(t for t, _ in rows)
                print("\t".join([load, name, k, str(len(rows)), f"{tps:.3f}"] + vals))


if __name__ == "__main__":
    main()
