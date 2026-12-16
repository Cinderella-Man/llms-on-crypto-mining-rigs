#!/usr/bin/env python3
"""R276 (Q2019): the soft_max and sum_rows launch groups in the deep lane's group profiles (GGML_CUDA_PROFILE_MODE=group,
one CSV per load: device,eval,host_ms,group,label,us), the control arm against the switch's arm.

    python3 -I profile_rows.py OUT gref:gshort dref:dshort > profile_rows.tsv

OUT holds gp-<arm>.csv or gp-<arm>.csv.gz. A launch group is keyed by its ops (the label's first word, e.g. SOFT_MAX or
the fused router's SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV) and its first node's name with the digits of an
unnamed node dropped (node_152 -> node_N). For every key that holds SOFT_MAX, SUM_ROWS or SUM (GGML_OP_SUM, which
reaches the same CUDA file when the build has no CUB): the launches, the total ms, the mean and the median us a launch
in each arm, and their differences. The median keeps a group's first-call launch (a warm-up, a module load) from
setting its value. The last rows of each pair are every launch group together, so a change anywhere else shows too.
Standard library only."""
import collections, csv, gzip, os, re, statistics, sys


def load(out, arm):
    p = os.path.join(out, f"gp-{arm}.csv")
    f = gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p)
    n, us = collections.Counter(), collections.Counter()
    each = collections.defaultdict(list)
    evals = set()
    for r in csv.DictReader(f):
        ops, _, name = r["label"].partition(" ")
        key = ops + " " + re.sub(r"^node_\d+$", "node_N", name)
        n[key] += 1
        us[key] += float(r["us"])
        each[key].append(float(r["us"]))
        evals.add((r["device"], r["eval"]))
    return n, us, each, len(evals)


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    print("control\tarm\tgroup\tcontrol_launches\tarm_launches\tcontrol_ms\tarm_ms\tcontrol_us_a_launch\tarm_us_a_launch"
          "\tdiff_us_a_launch\tdiff_pct\tcontrol_median_us\tarm_median_us\tdiff_median_pct")
    for pair in pairs:
        c, a = pair.split(":")
        (nc, uc, xc, ec), (na, ua, xa, ea) = load(out, c), load(out, a)
        ops = lambda k: k.split(" ")[0].split("+")
        keys = sorted(k for k in set(nc) | set(na) if {"SOFT_MAX", "SUM_ROWS", "SUM"} & set(ops(k)))
        med = lambda x: statistics.median(x) if x else 0.0
        rows = [(k, nc[k], na[k], uc[k], ua[k], med(xc[k]), med(xa[k])) for k in keys]
        rows.append(("all launch groups", sum(nc.values()), sum(na.values()), sum(uc.values()), sum(ua.values()), 0.0, 0.0))
        rows.append((f"evaluations (device, eval) {ec} | {ea}", ec, ea, 0.0, 0.0, 0.0, 0.0))
        for k, lc, la, tc, ta, dc, da in rows:
            mc = tc / lc if lc else 0.0
            ma = ta / la if la else 0.0
            d = ma - mc
            pct = d / mc * 100 if mc else 0.0
            mp = (da - dc) / dc * 100 if dc else 0.0
            print(f"{c}\t{a}\t{k}\t{lc}\t{la}\t{tc / 1000:.3f}\t{ta / 1000:.3f}\t{mc:.2f}\t{ma:.2f}\t{d:+.2f}\t{pct:+.1f}"
                  f"\t{dc:.2f}\t{da:.2f}\t{mp:+.1f}")


if __name__ == "__main__":
    main()
