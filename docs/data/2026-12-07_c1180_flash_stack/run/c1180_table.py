#!/usr/bin/env python3
"""c1180_table.py: C1180's tables (Q1916, the Flash-Next half) from run.sh's llama-perplexity logs, and the rule.

    python3 -I c1180_table.py <WORK> <dest folder>

Reads WORK/<pass>/<arm>.<depth>.log for the passes L and S (12 stretches of 8,192 tokens, arms b, a, b2, a2 against
Swift-1.5's Q8_0 reference), Ld and Sd (the same stretches, a against b's own logits), W (one window of 65,536, a, b2
and a2 against b's own logits) and V if it ran. Writes kld.tsv, chunks.tsv, paired.tsv, verdict.tsv, checks.tsv and
runs.tsv to the dest folder. The rule is the one run.sh's header fixed before the run: in L and S (and V), per stretch
i, D_i = KLD(a)_i - KLD(b)_i against the Q8_0 reference; mean, SE = sd/sqrt(12), t = mean/SE; the repeats' spread
s = max(|mean KLD(a2) - mean KLD(a)|, |mean KLD(b2) - mean KLD(b)|); the stack costs quality in that reading when
mean D > s and t >= 3, otherwise no measurable cost. Top-token disagreement and the ln PPL ratio are reported by the
same form. Ld, Sd and W are sizes, reported without a rule.
"""
import math
import os
import re
import sys

PAT = {
    "kld": r"^Mean    KLD:\s+(\S+) ±\s+(\S+)",
    "same_top": r"^Same top p:\s+(\S+) ±\s+(\S+) %",
    "kld_max": r"^Maximum KLD:\s+(\S+)",
    "kld_p999": r"^99\.9%   KLD:\s+(\S+)",
    "kld_p99": r"^99\.0%   KLD:\s+(\S+)",
    "kld_p90": r"^90\.0%   KLD:\s+(\S+)",
    "kld_median": r"^Median  KLD:\s+(\S+)",
    "rms_dp": r"^RMS Δp    :\s+(\S+) ±\s+(\S+) %",
    "ppl": r"^Mean PPL\(Q\)\s+:\s+(\S+) ±\s+(\S+)",
    "ppl_base": r"^Mean PPL\(base\)\s+:\s+(\S+) ±\s+(\S+)",
    "ln_ppl_ratio": r"^Mean ln\(PPL\(Q\)/PPL\(base\)\)\s+:\s+(\S+) ±\s+(\S+)",
}
COLS = ["pass", "arm", "against", "chunks", "ctx", "scored_tokens", "kld", "kld_se", "same_top_pct", "same_top_se",
        "kld_max", "kld_p999", "kld_p99", "kld_p90", "kld_median", "rms_dp_pct", "ppl", "ppl_base", "ln_ppl_ratio",
        "ln_ppl_ratio_se"]
SEEN_T = 3.0
Q8 = "Swift-1.5 Q8_0 (FN1b)"
# pass: (depth, chunks, arms scored, what they are scored against)
PASSES = {
    "L": (8192, 12, ("b", "a", "b2", "a2"), Q8),
    "S": (8192, 12, ("b", "a", "b2", "a2"), Q8),
    "V": (8192, 12, ("b", "a", "b2", "a2"), Q8),
    "Ld": (8192, 12, ("a",), "b (its own logits)"),
    "Vd": (8192, 12, ("a",), "b (its own logits)"),
    "Sd": (8192, 12, ("a",), "b (its own logits)"),
    "W": (65536, 1, ("a", "b2", "a2"), "b (its own logits)"),
}
HOPS = re.compile(r"card hops in (\S+) before layers (\S+)")
TAPER = re.compile(r"micro-batch taper (\S+) \(n_ubatch (\d+)\)")
FA = re.compile(r"(?:flash_attn\s*=\s*|resolve_fused_ops: Flash Attention )(\S+)\s*$")
NUBATCH = re.compile(r"n_ubatch\s*=\s*(\d+)")
NBATCH = re.compile(r"n_batch\s*=\s*(\d+)")
SPARSE = re.compile(r"sparse", re.I)
PLAN = re.compile(r"ubatch taper: (\d+) tokens, head (\d), tail (\d), \d+ ubatches: (\S+)")
PREFIX = re.compile(r"^[0-9.]+ [IWED] ")
NAMES = {0: "ln_ppl_ratio", 1: "kld", 2: "top_differs_pct"}


def parse(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = PREFIX.sub("", line.rstrip("\n"))
            for k, p in PAT.items():
                m = re.match(p, line)
                if m:
                    out[k] = m.groups()
    return out


def scan(path, pat):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        return [m.groups() for line in f for m in [pat.search(line)] if m]


def count(path, pat):
    if not os.path.exists(path):
        return 0
    with open(path, encoding="utf-8", errors="replace") as f:
        return sum(1 for line in f if pat.search(line))


def chunks(path):
    """Each chunk's own (ln PPL ratio, KLD, same top %) from llama-perplexity --kl-divergence's running-mean lines
    (C976's reader: chunk k's own value is k*M_k - (k-1)*M_(k-1))."""
    cum = []
    if not os.path.exists(path):
        return cum
    pat = re.compile(r"^\s*(\d+)\s+\S+ ±\s+\S+\s+(\S+) ±\s+\S+\s+(\S+) ±\s+\S+\s+\S+ ±\s+\S+ %\s+(\S+) ±\s+\S+ %")
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = re.sub(r"^.*seconds per pass - ETA(\s+[\d.]+ (minutes|seconds|hours))?", "", line.rstrip("\n"))
            line = PREFIX.sub("", line)
            m = pat.match(line)
            if m:
                cum.append((int(m.group(1)), float(m.group(2)), float(m.group(3)), float(m.group(4))))
    out = []
    for i, (k, ln, kl, top) in enumerate(cum):
        if i == 0:
            out.append((ln, kl, top))
        else:
            _, ln0, kl0, top0 = cum[i - 1]
            out.append((k * ln - (k - 1) * ln0, k * kl - (k - 1) * kl0, k * top - (k - 1) * top0))
    return out


def stats(xs):
    n = len(xs)
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else float("nan")
    se = sd / math.sqrt(n)
    return m, se, (m / se if se > 0 else (0.0 if m == 0 else float("inf")))


def write(path, header, rows):
    with open(path, "w", encoding="utf-8") as f:
        f.write("\t".join(header) + "\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")


def main():
    work, dest = sys.argv[1], sys.argv[2]
    summary, crow, prow, verdict, checks, runs = [], [], [], [], [], []
    per = {}
    for p, (depth, nch, arms, against) in PASSES.items():
        if not os.path.isdir(os.path.join(work, p)):
            continue
        rt = os.path.join(work, p, "runs.tsv")
        if os.path.exists(rt):
            with open(rt, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i:
                        runs.append([p] + line.rstrip("\n").split("\t"))
        names = (("b",) if against != Q8 else ()) + arms
        for arm in names:
            path = os.path.join(work, p, f"{arm}.{depth}.log")
            if not os.path.exists(path):
                continue
            hops = sorted(set(scan(path, HOPS)))
            taper = sorted(set(scan(path, TAPER)))
            fa = [x[0] for x in scan(path, FA)]  # the setting, then what auto resolved to
            nub = sorted(set(x[0] for x in scan(path, NUBATCH)))
            nb = sorted(set(x[0] for x in scan(path, NBATCH)))
            plans = {}
            for n, h, t, pl in scan(path, PLAN):
                k = f"{n} tokens head {h} tail {t}: {pl}"
                plans[k] = plans.get(k, 0) + 1
            checks.append([p, arm, "; ".join(f"{t} before {l}" for t, l in hops) or "none",
                           "; ".join(f"{s} (n_ubatch {u})" for s, u in taper) or "none", " -> ".join(fa) or "?",
                           ",".join(nb) or "?", ",".join(nub) or "?", count(path, SPARSE),
                           "; ".join(f"{k} x{v}" for k, v in sorted(plans.items())) or "none logged"])
            if arm not in arms:
                continue  # the arm that wrote the reference
            r = parse(path)
            if "kld" not in r:
                continue
            summary.append([p, arm, against, nch, depth, nch * (depth - 1 - depth // 2), r["kld"][0], r["kld"][1],
                            r["same_top"][0], r["same_top"][1], r["kld_max"][0], r["kld_p999"][0], r["kld_p99"][0],
                            r["kld_p90"][0], r["kld_median"][0], r["rms_dp"][0], r["ppl"][0], r["ppl_base"][0],
                            *r.get("ln_ppl_ratio", ("", ""))])
            per[(p, arm)] = [(ln, kl, 100.0 - top) for ln, kl, top in chunks(path)]
            for k, (ln, kl, td) in enumerate(per[(p, arm)], 1):
                crow.append([p, arm, k, f"{ln:.5f}", f"{kl:.5f}", f"{100.0 - td:.3f}"])
    write(os.path.join(dest, "kld.tsv"), COLS, summary)
    write(os.path.join(dest, "chunks.tsv"), ["pass", "arm", "chunk", "ln_ppl_ratio", "kld", "same_top_pct"], crow)
    write(os.path.join(dest, "checks.tsv"), ["pass", "arm", "hop_cast", "taper", "flash_attn", "n_batch", "n_ubatch",
                                             "sparse_lines", "call_plans"], checks)
    write(os.path.join(dest, "runs.tsv"), ["pass", "arm", "depth", "ub", "exit", "start", "end"], runs)

    def add(p, form, pair, idx, xs):
        m, se, t = stats(xs)
        prow.append([p, form, pair, NAMES[idx], len(xs), f"{m:.6f}", f"{se:.6f}", f"{t:.2f}"])
        return m, se, t

    # each arm alone, per stretch
    for (p, arm), xs in sorted(per.items()):
        if len(xs) > 1:
            for idx in (1, 2, 0):
                add(p, "alone", arm, idx, [x[idx] for x in xs])

    def pair(p, x, y):
        a, b = per.get((p, x)), per.get((p, y))
        if not a or not b or len(a) != len(b) or len(a) < 2:
            return None
        res = {}
        for idx in (1, 2, 0):
            res[idx] = add(p, f"against {y}", f"{x} - {y}", idx, [u[idx] - v[idx] for u, v in zip(a, b)])
        if all(v[1] > 0 for v in b):
            add(p, f"against {y}, divided by it", f"({x} - {y}) / {y}", 1, [(u[1] - v[1]) / v[1] for u, v in zip(a, b)])
        return res

    ppl_bases = {}
    for row in summary:
        ppl_bases.setdefault(row[0], set()).add(row[17])
    for p in ("L", "S", "V"):
        if (p, "a") not in per:
            continue
        res = pair(p, "a", "b")
        pair(p, "a2", "a")
        pair(p, "b2", "b")
        pair(p, "a2", "b2")
        kl = {arm: float(r[6]) for r0 in [None] for r in summary if r[0] == p for arm in [r[1]]}
        if res is None or not all(x in kl for x in ("a", "b", "a2", "b2")):
            continue
        s = max(abs(kl["a2"] - kl["a"]), abs(kl["b2"] - kl["b"]))
        m, se, t = res[1]
        cost = m > s and t >= SEEN_T
        verdict.append([p, "kld: mean of a - b per stretch", f"{m:.6f} ± {se:.6f} (t {t:.2f})",
                        f"repeats' spread {s:.6f}", "the stack costs quality (beyond the spread and t >= 3)" if cost
                        else "no measurable cost (within the spread or t < 3)"])
        mt, set_, tt = res[2]
        verdict.append([p, "top token differs: mean of a - b per stretch (points, reported)",
                        f"{mt:.4f} ± {set_:.4f} (t {tt:.2f})", "", ""])
        ml, sel, tl = res[0]
        verdict.append([p, "ln PPL ratio: mean of a - b per stretch (reported)", f"{ml:.6f} ± {sel:.6f} (t {tl:.2f})",
                        "", ""])
        verdict.append([p, "validity: one reference perplexity for every arm", ", ".join(sorted(ppl_bases[p])), "one",
                        "pass" if len(ppl_bases[p]) == 1 else "FAIL"])
    # the hop cast and the taper where they belong
    for c in checks:
        p, arm, hops, taper = c[0], c[1], c[2], c[3]
        if arm in ("a", "a2"):
            ok_h = hops == "q8_0 before 6,12,18,24,29,35,40,46"
            ok_t = taper.startswith("short=1400:64,cuts=1")
        else:
            ok_h, ok_t = hops == "none", taper == "none"
        verdict.append([p, f"validity: {arm}'s logs (hop cast, taper)", f"{hops}; {taper}",
                        "a: the cast before the eight layers and the taper; b: neither", "pass" if ok_h and ok_t
                        else "FAIL"])
    write(os.path.join(dest, "paired.tsv"), ["pass", "form", "pair", "measure", "n", "mean", "se", "t"], prow)
    write(os.path.join(dest, "verdict.tsv"), ["pass", "check", "value", "rule", "result"], verdict)
    for v in verdict:
        print("\t".join(v))


if __name__ == "__main__":
    main()
