#!/usr/bin/env python3
"""R265: each card's memory per load of the deep lane, from its card log, and each arm's difference from the preset.

  python3 -I lane_mem.py OUT [TOTAL_MIB] > mem_cards.tsv

OUT is the deep lane's results folder (cards.csv: one row every 0.5 s, gN_used_mib per card; console.txt with
"HH:MM:SS server LOAD up after N s" and "HH:MM:SS LOAD LOAD done"). Per load and card: the used MiB at the first
sample after the server answered (after the load, before the first request) and the highest used MiB until the load
ended; with TOTAL_MIB (a card's memory as nvidia-smi gives it) also the least free MiB. Then, per lookahead arm and
card, the difference of the means from the preset's loads (unprofiled loads only: pre*, la*, la0*, la5*; the
profilers' own buffers would count otherwise). Standard library only.
"""
import csv
import re
import statistics
import sys


def main():
    out = sys.argv[1]
    total = int(sys.argv[2]) if len(sys.argv) > 2 else None
    up, done, arm = {}, {}, {}
    for ln in open(f"{out}/console.txt", errors="replace"):
        m = re.match(r"(\d\d:\d\d:\d\d) LOAD (\S+) \((\S+)\)$", ln.strip())
        if m:
            arm[m.group(2)] = m.group(3)
        m = re.match(r"(\d\d:\d\d:\d\d) server (\S+) up after", ln)
        if m:
            up[m.group(2)] = m.group(1)
        m = re.match(r"(\d\d:\d\d:\d\d) LOAD (\S+) done", ln)
        if m:
            done[m.group(2)] = m.group(1)
    rows = []
    with open(f"{out}/cards.csv") as f:
        head = None
        for r in csv.reader(f):
            if not r or r[0].startswith("#"):
                continue
            if r[0] == "epoch":
                head = r
                continue
            if head:
                rows.append(dict(zip(head, r)))
    ncard = sum(1 for h in rows[0] if re.match(r"g\d+_used_mib$", h))
    res = {}
    print("load\tarm\tcard\tafter_load_mib\tpeak_mib" + ("\tleast_free_mib" if total else ""))
    for load in arm:
        if load not in up or load not in done or load == "warm":
            continue
        t0, t1 = up[load], done[load]
        sel = [r for r in rows if t0 <= r["time"][11:19] <= t1]
        if not sel:
            continue
        for c in range(ncard):
            v = [int(float(r[f"g{c}_used_mib"])) for r in sel if r.get(f"g{c}_used_mib")]
            a, p = v[0], max(v)
            res[(load, c)] = (a, p)
            print(f"{load}\t{arm[load]}\t{c}\t{a}\t{p}" + (f"\t{total - p}" if total else ""))
    print()
    print("arm\tcard\tmeasure\tarm_loads\tpre_loads\tdiff_mib\tspread\tclass")
    plain = [l for l in arm if re.match(r"^(pre|la0?|la5)\d$", l) and (l, 0) in res]
    for x in sorted({arm[l] for l in plain} - {"pre"}):
        for c in range(ncard):
            for i, m in enumerate(("after_load", "peak")):
                av = [res[(l, c)][i] for l in plain if arm[l] == x]
                bv = [res[(l, c)][i] for l in plain if arm[l] == "pre"]
                if len(av) < 2 or len(bv) < 2:
                    continue
                d = statistics.mean(av) - statistics.mean(bv)
                sp = max(max(av) - min(av), max(bv) - min(bv))
                cls = "negligible" if abs(d) <= sp else ("gain" if d < 0 else "loss")
                print(f"{x}\t{c}\t{m}\t{' '.join(map(str, av))}\t{' '.join(map(str, bv))}\t{d:+.1f}\t{sp}\t{cls}")


if __name__ == "__main__":
    main()
