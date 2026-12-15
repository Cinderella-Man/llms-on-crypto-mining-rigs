#!/usr/bin/env python3
"""c1237_table.py: C1237's tables (Q1986, 8-bit hyper-connections on Flash-Next's v5 file) from run.sh's logs, and the
rule. C1180's c1180_table.py with the arms u (the unmodified file), h (the 8-bit file) and their repeats u2, h2.

    python3 -I c1237_table.py <WORK> <dest folder>

Reads WORK/<pass>/<arm>.8192.log for the passes L, S and V (12 stretches of 8,192 tokens, arms u, h, u2, h2 against
Swift-1.5's Q8_0 reference) and Ld, Sd and Vd (the same stretches, h against u's own logits). Writes kld.tsv,
chunks.tsv, paired.tsv, verdict.tsv, checks.tsv and runs.tsv to the dest folder. The rule is the one run.sh's header
fixed before the run: in L, S and V, per stretch i, D_i = KLD(h)_i - KLD(u)_i against the Q8_0 reference; mean,
SE = sd/sqrt(12), t = mean/SE; the repeats' spread s = max(|mean KLD(h2) - mean KLD(h)|, |mean KLD(u2) - mean KLD(u)|);
the 8-bit file costs quality in that reading when mean D > s and t >= 3, otherwise no measurable cost. The cost is
also given as a share of u's own distance. Top-token disagreement and the ln PPL ratio are reported by the same form.
Ld, Sd and Vd are sizes, reported without a rule.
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
COLS = ["pass", "arm", "file", "against", "chunks", "ctx", "scored_tokens", "kld", "kld_se", "same_top_pct",
        "same_top_se", "kld_max", "kld_p999", "kld_p99", "kld_p90", "kld_median", "rms_dp_pct", "ppl", "ppl_base",
        "ln_ppl_ratio", "ln_ppl_ratio_se"]
SEEN_T = 3.0
DEPTH, NCH = 8192, 12
Q8 = "Swift-1.5 Q8_0 (FN1b)"
FILES = {"u": "unmodified (hyper-connections BF16)", "u2": "unmodified (hyper-connections BF16)",
         "h": "8-bit (hyper-connections Q8_0, router F16)", "h2": "8-bit (hyper-connections Q8_0, router F16)"}
# pass: (arms scored, what they are scored against)
PASSES = {
    "L": (("u", "h", "u2", "h2"), Q8),
    "S": (("u", "h", "u2", "h2"), Q8),
    "V": (("u", "h", "u2", "h2"), Q8),
    "Ld": (("h",), "u (its own logits)"),
    "Sd": (("h",), "u (its own logits)"),
    "Vd": (("h",), "u (its own logits)"),
}
HOPS = re.compile(r"card hops in (\S+) before layers (\S+)")
TAPER = re.compile(r"micro-batch taper (\S+) \(n_ubatch (\d+)\)")
FA = re.compile(r"(?:flash_attn\s*=\s*|resolve_fused_ops: Flash Attention )(\S+)\s*$")
NUBATCH = re.compile(r"n_ubatch\s*=\s*(\d+)")
NBATCH = re.compile(r"n_batch\s*=\s*(\d+)")
SPARSE = re.compile(r"sparse", re.I)
PLAN = re.compile(r"ubatch taper: (\d+) tokens, head (\d), tail (\d), \d+ ubatches: (\S+)")
TYPES = re.compile(r"llama_model_loader: - type\s+(\S+):\s+(\d+) tensors")
PREFIX = re.compile(r"^[0-9.]+ [IWED] ")
NAMES = {0: "ln_ppl_ratio", 1: "kld", 2: "top_differs_pct"}
HC_TENSORS = 290  # blk.*.hc_{attn,ffn}_{up,down,inject} (288) and output_hc_{up,down} (2): BF16 in u, Q8_0 in h
ROUTER_TENSORS = 96  # blk.*.ffn_gate_inp and blk.*.ffn_gate_inp_shexp (48 each): F32 in u, F16 in h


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
    for p, (arms, against) in PASSES.items():
        if not os.path.isdir(os.path.join(work, p)):
            continue
        rt = os.path.join(work, p, "runs.tsv")
        if os.path.exists(rt):
            with open(rt, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i:
                        runs.append([p] + line.rstrip("\n").split("\t"))
        names = (("u",) if against != Q8 else ()) + arms
        for arm in names:
            path = os.path.join(work, p, f"{arm}.{DEPTH}.log")
            if not os.path.exists(path):
                continue
            hops = sorted(set(scan(path, HOPS)))
            taper = sorted(set(scan(path, TAPER)))
            fa = [x[0] for x in scan(path, FA)]  # the setting, then what auto resolved to
            nub = sorted(set(x[0] for x in scan(path, NUBATCH)))
            nb = sorted(set(x[0] for x in scan(path, NBATCH)))
            types = {}
            for t, n in scan(path, TYPES):
                types[t] = int(n)
            plans = {}
            for n, h, t, pl in scan(path, PLAN):
                k = f"{n} tokens head {h} tail {t}: {pl}"
                plans[k] = plans.get(k, 0) + 1
            checks.append([p, arm, "; ".join(f"{t} before {l}" for t, l in hops) or "none",
                           "; ".join(f"{s} (n_ubatch {u})" for s, u in taper) or "none", " -> ".join(fa) or "?",
                           ",".join(nb) or "?", ",".join(nub) or "?", count(path, SPARSE),
                           " ".join(f"{t}:{n}" for t, n in sorted(types.items())) or "?",
                           "; ".join(f"{k} x{v}" for k, v in sorted(plans.items())) or "none logged"])
            if arm not in arms:
                continue  # the arm that wrote the reference
            r = parse(path)
            if "kld" not in r:
                continue
            summary.append([p, arm, FILES[arm], against, NCH, DEPTH, NCH * (DEPTH - 1 - DEPTH // 2), r["kld"][0],
                            r["kld"][1], r["same_top"][0], r["same_top"][1], r["kld_max"][0], r["kld_p999"][0],
                            r["kld_p99"][0], r["kld_p90"][0], r["kld_median"][0], r["rms_dp"][0], r["ppl"][0],
                            r["ppl_base"][0], *r.get("ln_ppl_ratio", ("", ""))])
            per[(p, arm)] = [(ln, kl, 100.0 - top) for ln, kl, top in chunks(path)]
            for k, (ln, kl, td) in enumerate(per[(p, arm)], 1):
                crow.append([p, arm, k, f"{ln:.5f}", f"{kl:.5f}", f"{100.0 - td:.3f}"])
    write(os.path.join(dest, "kld.tsv"), COLS, summary)
    write(os.path.join(dest, "chunks.tsv"), ["pass", "arm", "chunk", "ln_ppl_ratio", "kld", "same_top_pct"], crow)
    write(os.path.join(dest, "checks.tsv"), ["pass", "arm", "hop_cast", "taper", "flash_attn", "n_batch", "n_ubatch",
                                             "sparse_lines", "tensor_types", "call_plans"], checks)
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
            res["ratio"] = add(p, f"against {y}, divided by it", f"({x} - {y}) / {y}", 1,
                               [(u[1] - v[1]) / v[1] for u, v in zip(a, b)])
        return res

    ppl_bases = {}
    for row in summary:
        ppl_bases.setdefault(row[0], set()).add(row[18])
    for p in ("L", "S", "V"):
        if (p, "h") not in per:
            continue
        res = pair(p, "h", "u")
        pair(p, "h2", "h")
        pair(p, "u2", "u")
        pair(p, "h2", "u2")
        kl = {r[1]: float(r[7]) for r in summary if r[0] == p}
        if res is None or not all(x in kl for x in ("u", "h", "u2", "h2")):
            continue
        s = max(abs(kl["h2"] - kl["h"]), abs(kl["u2"] - kl["u"]))
        m, se, t = res[1]
        cost = m > s and t >= SEEN_T
        verdict.append([p, "kld: mean of h - u per stretch", f"{m:.6f} ± {se:.6f} (t {t:.2f})",
                        f"repeats' spread {s:.6f}", "the 8-bit file costs quality (beyond the spread and t >= 3)"
                        if cost else "no measurable cost (within the spread or t < 3)"])
        share = (kl["h"] - kl["u"]) / kl["u"]
        mr, ser, _ = res.get("ratio", (float("nan"), float("nan"), 0))
        verdict.append([p, "kld: as a share of u's own distance from the Q8_0 (reported)",
                        f"{100 * share:+.2f} % of {kl['u']:.6f} (whole text); per stretch {100 * mr:+.2f} ± "
                        f"{100 * ser:.2f} %", "", ""])
        mt, set_, tt = res[2]
        verdict.append([p, "top token differs: mean of h - u per stretch (points, reported)",
                        f"{mt:.4f} ± {set_:.4f} (t {tt:.2f})", "", ""])
        ml, sel, tl = res[0]
        verdict.append([p, "ln PPL ratio: mean of h - u per stretch (reported)", f"{ml:.6f} ± {sel:.6f} (t {tl:.2f})",
                        "", ""])
        verdict.append([p, "validity: one reference perplexity for every arm", ", ".join(sorted(ppl_bases[p])), "one",
                        "pass" if len(ppl_bases[p]) == 1 else "FAIL"])
    # every arm: the hop cast before the eight layers and the taper (the whole preset); h's tensor types are u's (the
    # same pass's u log) with the 290 hyper-connection tensors moved from BF16 to Q8_0 and the 96 router tensors from
    # F32 to F16, and nothing else
    def tdict(s):
        return {k: int(v) for k, v in (x.split(":") for x in s.split())} if s != "?" else {}

    utypes = {c[0]: tdict(c[8]) for c in checks if c[1] == "u"}
    for c in checks:
        p, arm, hops, taper, types = c[0], c[1], c[2], c[3], c[8]
        ok_h = hops == "q8_0 before 6,12,18,24,29,35,40,46"
        ok_t = taper.startswith("short=1400:64,cuts=1")
        want = dict(utypes.get(p, {}))
        if arm.startswith("h") and want:
            for t, d in (("bf16", -HC_TENSORS), ("q8_0", HC_TENSORS), ("f32", -ROUTER_TENSORS),
                         ("f16", ROUTER_TENSORS)):
                want[t] = want.get(t, 0) + d
        ok_ty = bool(want) and tdict(types) == want and want.get("bf16", 0) >= (HC_TENSORS if arm.startswith("u") else 0)
        verdict.append([p, f"validity: {arm}'s logs (hop cast, taper, tensor types)", f"{hops}; {taper}; {types}",
                        "the cast before the eight layers, the taper; " + ("u's types" if arm.startswith("u") else
                        f"u's with {HC_TENSORS} bf16 -> q8_0 and {ROUTER_TENSORS} f32 -> f16"),
                        "pass" if ok_h and ok_t and ok_ty else "FAIL"])
    write(os.path.join(dest, "paired.tsv"), ["pass", "form", "pair", "measure", "n", "mean", "se", "t"], prow)
    write(os.path.join(dest, "verdict.tsv"), ["pass", "check", "value", "rule", "result"], verdict)
    for v in verdict:
        print("\t".join(v))


if __name__ == "__main__":
    main()
