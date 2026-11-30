#!/usr/bin/env python3
"""verdict.py: R242's pass rule (Q1914) from prompt_parts.py's --tsv files of this run and of C1139.

  python3 -I verdict.py --now 1=prompt_parts.tsv --now 2=prompt_parts2.tsv \
      --before 1=<C1139>/prompt_parts.tsv --before 2=<C1139>/prompt_parts2.tsv \
      [--off 1=requests-ou1.csv] [--tsv verdict.tsv] > verdict.md

Both runs compare pmix-q2-fast (base) with gmix-q2 (other); this run's gmix-q2 arms have IQ1_M on MMQ, C1139's had
not. Per lane and prime:
  - the gap: gmix-q2's plain prompt time less pmix-q2-fast's, now and in C1139; what the switch won back two ways:
    C1139's gap less this run's (loads of two days and two builds), and, where --off gives a plain load of gmix-q2 on
    this build with the switch off, that load's time less the switch-on load's (one build); each against C1139's
    estimate of what IQ1_M on MMQ at Q2_0's rate with no host wait wins (its IQ1_M excess at f plus the pipeline loss,
    as in C1139's summary.md);
  - the host profile: per card, the host time inside the prime's evaluations for both files, now and in C1139, and
    how far cards 1 and 2 (the IQ1_M layers) sit from pmix-q2-fast's against the largest difference of any other card.
Standard library only."""
import argparse
import collections
import csv

ap = argparse.ArgumentParser()
ap.add_argument("--now", action="append", default=[])
ap.add_argument("--before", action="append", default=[])
ap.add_argument("--off", action="append", default=[])
ap.add_argument("--base", default="pmix")
ap.add_argument("--other", default="gmix")
ap.add_argument("--iq1-cards", default="1,2")
ap.add_argument("--tsv")
A = ap.parse_args()
IQ1 = [int(c) for c in A.iq1_cards.split(",")]


def read_tsv(path):
    d = collections.defaultdict(dict)
    with open(path, newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rq, s = r["request"], r["section"]
            if s == "prompt":
                d[rq][("prompt", r["key"], r["file"])] = (int(r["count"]), float(r["ms"]))
            elif s == "host":
                d[rq][("host", int(r["key"]), r["file"])] = (int(r["count"]), float(r["ms"]))
            elif s == "price":
                d[rq][("price", r["key"])] = float(r["ms"])
    return d


def lanes(specs, reader):
    out = {}
    for s in specs:
        lane, _, path = s.partition("=")
        out[lane] = reader(path)
    return out


def read_off(path):
    with open(path, newline="") as f:
        return {f"{r['kind']} d{r['depth']}": (int(r["prompt_n"]), float(r["prompt_ms"])) for r in csv.DictReader(f)
                if r["kind"] == "prime"}


NOW, BEF, OFF = lanes(A.now, read_tsv), lanes(A.before, read_tsv), lanes(A.off, read_off)
B, O = A.base, A.other
long = []
P = print
P("# R242's verdict: IQ1_M on MMQ against C1139's estimate\n")
P("## The primes' gap (plain loads, ms)\n")
P(f"| lane | prime | tokens read | `{B}` now | `{O}` now (switch on) | gap now | `{O}` now, switch off | "
  f"C1139 `{B}` | C1139 `{O}` | C1139 gap | won back: C1139's gap less now's | won back: switch off less on | "
  "C1139's estimate | won back / estimate (two days; one build) |")
P("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for lane in sorted(NOW):
    for rq in sorted(NOW[lane], key=lambda k: int(k.split()[1][1:])):
        v = NOW[lane][rq]
        if ("prompt", "plain", B) not in v or ("prompt", "plain", O) not in v:
            continue
        n, pb = v[("prompt", "plain", B)]
        no, po = v[("prompt", "plain", O)]
        gap = po - pb
        w = BEF.get(lane, {}).get(rq, {})
        cb = w.get(("prompt", "plain", B))
        co = w.get(("prompt", "plain", O))
        cgap = co[1] - cb[1] if cb and co else None
        est = w.get(("price", "iq1_m"), 0.0) + w.get(("price", "pipeline_loss"), 0.0) if w else None
        off = OFF.get(lane, {}).get(rq)
        won1 = cgap - gap if cgap is not None else None
        won2 = off[1] - po if off else None
        f = lambda x, s="+,.1f": "-" if x is None else format(x, s)
        share = []
        for x in (won1, won2):
            share.append(f"{100 * x / est:.1f} %" if x is not None and est else "-")
        P(f"| {lane} | {rq} | {n:,} | {pb:,.1f} ({n * 1000 / pb:.1f} tok/s) | {po:,.1f} ({no * 1000 / po:.1f}) | "
          f"{gap:+,.1f} ({100 * gap / pb:+.1f} %) | {f(off[1] if off else None, ',.1f')} | "
          f"{f(cb[1] if cb else None, ',.1f')} | {f(co[1] if co else None, ',.1f')} | {f(cgap)} | {f(won1)} | {f(won2)} | "
          f"{f(est, '+,.0f')} | {share[0]}; {share[1]} |")
        long += [("gap", lane, rq, "now", f"{gap:.3f}"), ("gap", lane, rq, "c1139", "" if cgap is None else f"{cgap:.3f}"),
                 ("won", lane, rq, "c1139_less_now", "" if won1 is None else f"{won1:.3f}"),
                 ("won", lane, rq, "off_less_on", "" if won2 is None else f"{won2:.3f}"),
                 ("won", lane, rq, "estimate", "" if est is None else f"{est:.3f}"),
                 ("plain", lane, rq, B, f"{pb:.3f}"), ("plain", lane, rq, O, f"{po:.3f}")]
        if off:
            long.append(("plain", lane, rq, O + "_off", f"{off[1]:.3f}"))
P()
P("## The host's wait (host profile, ms of host time inside each card's evaluations of the prime)\n")
for lane in sorted(NOW):
    for rq in sorted(NOW[lane], key=lambda k: int(k.split()[1][1:])):
        v = NOW[lane][rq]
        cards = sorted({k[1] for k in v if k[0] == "host"})
        if not cards:
            continue
        w = BEF.get(lane, {}).get(rq, {})
        P(f"### Lane {lane}, {rq}\n")
        P(f"| Card | `{B}` now | `{O}` now (switch on) | difference now | C1139 `{B}` | C1139 `{O}` | C1139 difference |")
        P("|---:|---:|---:|---:|---:|---:|---:|")
        diffs = {}
        for c in cards:
            b, o = v.get(("host", c, B)), v.get(("host", c, O))
            cb, co = w.get(("host", c, B)), w.get(("host", c, O))
            d = o[1] - b[1]
            diffs[c] = d
            cd = f"{co[1] - cb[1]:+,.1f}" if cb and co else "-"
            mark = "**" if c in IQ1 else ""
            P(f"| {mark}{c}{mark} | {b[1]:,.1f} | {mark}{o[1]:,.1f}{mark} | {mark}{d:+,.1f}{mark} | "
              f"{cb[1] if cb else 0:,.1f} | {co[1] if co else 0:,.1f} | {cd} |")
            long += [("host", lane, rq, f"{c}:{B}", f"{b[1]:.3f}"), ("host", lane, rq, f"{c}:{O}", f"{o[1]:.3f}")]
        rest = max(abs(d) for c, d in diffs.items() if c not in IQ1)
        P(f"\nCards {', '.join(map(str, IQ1))}: {', '.join(f'{diffs[c]:+,.1f}' for c in IQ1)} ms from `{B}`'s; the largest "
          f"difference of any other card: {rest:,.1f} ms.\n")
        long.append(("host_rest_max", lane, rq, "", f"{rest:.3f}"))
if A.tsv:
    with open(A.tsv, "w") as fh:
        fh.write("section\tlane\trequest\tkey\tms\n")
        for r in long:
            fh.write("\t".join(str(x) for x in r) + "\n")
