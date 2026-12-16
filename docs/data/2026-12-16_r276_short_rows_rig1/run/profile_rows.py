#!/usr/bin/env python3
"""R276 (Q2019): the soft_max and sum_rows launch groups in the deep lane's group profiles (GGML_CUDA_PROFILE_MODE=group,
one CSV per load: device,eval,host_ms,group,label,us), the control arm against the switch's arm.

    python3 -I profile_rows.py OUT gref:gshort dref:dshort > profile_rows.tsv

OUT holds gp-<arm>.csv or gp-<arm>.csv.gz. A launch group is keyed by its ops (the label's first word, e.g. SOFT_MAX or
the fused router's SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV) and its first node's name with the digits of an
unnamed node dropped (node_152 -> node_N). For every key that holds SOFT_MAX or SUM_ROWS: the launches, the total ms and
the mean us a launch in each arm, and their difference. The last rows of each pair are every launch group together, so
a change anywhere else shows too. Standard library only."""
import collections, csv, gzip, os, re, sys


def load(out, arm):
    p = os.path.join(out, f"gp-{arm}.csv")
    f = gzip.open(p + ".gz", "rt") if os.path.exists(p + ".gz") else open(p)
    n, us = collections.Counter(), collections.Counter()
    evals = set()
    for r in csv.DictReader(f):
        ops, _, name = r["label"].partition(" ")
        key = ops + " " + re.sub(r"^node_\d+$", "node_N", name)
        n[key] += 1
        us[key] += float(r["us"])
        evals.add((r["device"], r["eval"]))
    return n, us, len(evals)


def main():
    out, pairs = sys.argv[1], sys.argv[2:]
    print("control\tarm\tgroup\tcontrol_launches\tarm_launches\tcontrol_ms\tarm_ms\tcontrol_us_a_launch\tarm_us_a_launch"
          "\tdiff_us_a_launch\tdiff_pct")
    for pair in pairs:
        c, a = pair.split(":")
        (nc, uc, ec), (na, ua, ea) = load(out, c), load(out, a)
        keys = sorted(k for k in set(nc) | set(na) if "SOFT_MAX" in k or "SUM_ROWS" in k)
        rows = [(k, nc[k], na[k], uc[k], ua[k]) for k in keys]
        rows.append(("all launch groups", sum(nc.values()), sum(na.values()), sum(uc.values()), sum(ua.values())))
        rows.append((f"evaluations (device, eval) {ec} | {ea}", ec, ea, 0.0, 0.0))
        for k, lc, la, tc, ta in rows:
            mc = tc / lc if lc else 0.0
            ma = ta / la if la else 0.0
            d = ma - mc
            pct = d / mc * 100 if mc else 0.0
            print(f"{c}\t{a}\t{k}\t{lc}\t{la}\t{tc / 1000:.3f}\t{ta / 1000:.3f}\t{mc:.2f}\t{ma:.2f}\t{d:+.2f}\t{pct:+.1f}")


if __name__ == "__main__":
    main()
