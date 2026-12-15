#!/usr/bin/env python3
"""hc8_parts.py SIGS BASE ARM > parts.tsv

R270 (Q2006): the decode step's launch groups by the weights the 8-bit hyper-connection file retyped, from R264's
hc_profile.py signature table (sigs_NAME.tsv: per signature, groups a step and us a step per trace). BASE is the
maker's file (hyper-connection projections BF16, router F32), ARM the 8-bit file (projections Q8_0, router F16).
Standard library only.

Parts: each hyper-connection projection by name (hc_attn_up, hc_attn_down, hc_attn_inject, hc_ffn_up, hc_ffn_down,
hc_ffn_inject, output_hc_up, output_hc_down), the router (ffn_gate_inp) and the shared expert's gate
(ffn_gate_inp_shexp), the hyper-connection ops without a weight (DSV4_HC_PRE, DSV4_HC_POST), every other signature
whose us a step differs by at least MIN_US (default 30) on its own line, and the rest summed. A group holding more than
one of these weights is its own part, named by all of them. Per part: signatures, groups a step and us a step in
each file, the difference, us a call (a group), and the same less the profiler's own cost a group (EVENT_US, default
7.6, C140), an estimate. The last line is the whole step.
"""
import csv, os, sys

RETYPED = ("hc_attn_up", "hc_attn_down", "hc_attn_inject", "hc_ffn_up", "hc_ffn_down", "hc_ffn_inject",
           "output_hc_up", "output_hc_down", "ffn_gate_inp", "ffn_gate_inp_shexp")
HC_OPS = ("DSV4_HC_PRE", "DSV4_HC_POST")


def part(sig):
    ops, _, names = sig.partition(" ")
    hit = [n for n in names.split() if n in RETYPED]
    if hit:
        return " + ".join(dict.fromkeys(hit))
    if any(o in ops.split("+") for o in HC_OPS):
        return "hc ops: " + ops
    return None


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    path, base, arm = sys.argv[1:]
    ev = float(os.environ.get("EVENT_US", "7.6"))
    min_us = float(os.environ.get("MIN_US", "30"))
    acc = {}
    order = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            bg, bu = float(r[f"{base}_groups"]), float(r[f"{base}_us"])
            ag, au = float(r[f"{arm}_groups"]), float(r[f"{arm}_us"])
            p = part(r["signature"])
            if p is None:
                p = "other: " + r["signature"] if abs(au - bu) >= min_us else "the rest"
            if p not in acc:
                acc[p] = [0, 0.0, 0.0, 0.0, 0.0]
                order.append(p)
            a = acc[p]
            a[0] += 1
            a[1] += bg
            a[2] += bu
            a[3] += ag
            a[4] += au
    key = lambda p: (0 if p in RETYPED or " + " in p else 1 if p.startswith("hc ops") else 3 if p == "the rest" else 2,
                     RETYPED.index(p) if p in RETYPED else 0, -abs(acc[p][4] - acc[p][2]))
    print("part\tsignatures\t" + "\t".join([f"{base}_groups", f"{base}_us", f"{arm}_groups", f"{arm}_us",
          f"{arm}_less_{base}_us", f"{base}_us_call", f"{arm}_us_call", f"{base}_us_call_est", f"{arm}_us_call_est",
          f"{arm}_less_{base}_us_est"]))
    tot = [0, 0.0, 0.0, 0.0, 0.0]
    for p in sorted(order, key=key):
        n, bg, bu, ag, au = acc[p]
        for i, v in enumerate(acc[p]):
            tot[i] += v
        bc = bu / bg if bg else 0.0
        ac = au / ag if ag else 0.0
        print(f"{p}\t{n}\t{bg:.2f}\t{bu:.2f}\t{ag:.2f}\t{au:.2f}\t{au - bu:+.2f}\t{bc:.2f}\t{ac:.2f}\t"
              f"{bc - ev if bg else 0:.2f}\t{ac - ev if ag else 0:.2f}\t{(au - ev * ag) - (bu - ev * bg):+.2f}")
    n, bg, bu, ag, au = tot
    print(f"the step\t{n}\t{bg:.2f}\t{bu:.2f}\t{ag:.2f}\t{au:.2f}\t{au - bu:+.2f}\t\t\t\t\t"
          f"{(au - ev * ag) - (bu - ev * bg):+.2f}")


if __name__ == "__main__":
    main()
