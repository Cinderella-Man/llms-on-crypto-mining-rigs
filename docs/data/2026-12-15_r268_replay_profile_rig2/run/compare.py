#!/usr/bin/env python3
"""compare.py: R268's (Q1999) tables: Flash-Next's step and four-token verify pass with upstream's replay rollback
(LLAMA_RS_REPLAY=1, arm rsr) against the preset's snapshots (arm pre), from one deep-lane run (r268.sh) read by
tables.sh.

  python3 -I compare.py --out OUT --res RES [--names d0p1,d0p2,d0s,d4096p1,d4096p2,d4096s] [--skip 3] > compare.md

OUT is the deep lane's results (requests.csv, st-<load>.jsonl); RES the tables (split/<load>.tsv from step_split.py,
verify/<load>/<request>/ from verify_parts.py, passes/<load>-<request>.tsv from pass_table.py). Loads: pre1, pre2,
rsr1, rsr2 (no profiler), hpre1, hpre2, hrsr1, hrsr2 (host profile and step trace), gpre1, gpre2, grsr1, grsr2 (group
profile). Writes the tables to stdout and their values to RES/compare.tsv (table, depth, request, load, name, value).

1. The replies: every load's token ids per request, the drafted and accepted tokens.
2. The step without a profiler: the server's generation time over its steps (generated tokens less the accepted
   drafts), each load by value; the arms' means, their difference, the spread (the larger of the two arms' ranges)
   and the class: gain or loss when the difference passes the spread, negligible otherwise.
3. The step split (host profile, step_split.py): the means over a request's generation steps from step --skip on of
   the step, the verify pass's span, its GPU time on the nine cards, the rest of its span, and the draft's part (the
   step less the verify pass's span).
4. The verify pass by where its GPU time goes (group profile, verify_parts.py's buckets over its typical passes).
5. The launch groups whose time differs between the arms (group profile, verify_parts.py's labels.tsv, mean of the two
   loads of each arm, every card).
6. By the tokens a pass replays: from the step trace, the kept tokens of the step before (1 + its accepted drafts
   after a verify of 2 to 4 tokens, the whole batch after a prompt call of 2 to 4 tokens, 0 after anything else), set
   beside each generation step's verify GPU time (host profile, the same load) and beside each verify pass's gated
   delta net time (group profile, matched to the trace of the same arm's host-profile load with the same index; the
   replies are the same, so the steps are). The snapshot arm gets the same count as a control. A line fitted by least
   squares gives the ms a replayed token costs.
7. The typical verify pass by kernel kind (pass_table.py's groups: the gated delta net, the short convolution with its
   conv-state write, upstream's q and k normalization, the recurrent state's other rows, everything else), with the
   launch groups a pass.
Standard library only.
"""
import argparse, collections, csv, json, os, statistics, sys

ARMS = {"pre": ["pre1", "pre2"], "rsr": ["rsr1", "rsr2"]}
HOST = {"pre": ["hpre1", "hpre2"], "rsr": ["hrsr1", "hrsr2"]}
GROUP = {"pre": ["gpre1", "gpre2"], "rsr": ["grsr1", "grsr2"]}
TSV = []


def keep(table, depth, req, load, name, value):
    TSV.append((table, depth, req, load, name, value))


def fmt(x, d=2):
    return "–" if x is None or x != x else f"{x:.{d}f}"


def table(head, rows):
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" if i == 0 else "---:" for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def cls(a, b, lower_is_gain=True):
    """a: the control's loads, b: the arm's -> (diff of means, spread, class)."""
    if len(a) < 2 or len(b) < 2:
        return float("nan"), float("nan"), "–"
    d = statistics.mean(b) - statistics.mean(a)
    sp = max(max(a) - min(a), max(b) - min(b))
    if abs(d) <= sp:
        return d, sp, "negligible"
    better = d < 0 if lower_is_gain else d > 0
    return d, sp, "gain" if better else "loss"


def req_name(r):
    if r["kind"] == "decode":
        return f"d{r['depth']}p{r['pass']}"
    if r["kind"] == "sample":
        return f"d{r['depth']}s"
    return None


def read_requests(path):
    out = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            n = req_name(r)
            if n and r["load"] != "warm":
                out[(r["load"], n)] = r
    return out


def trace_pieces(path, names, gap_ms=3000.0, min_lines=45):
    """the step trace cut at pauses -> {request name: [(tok, drf, acc)]}, the generation pieces in order."""
    if not os.path.exists(path):
        return {}
    pieces, cur, last = [], [], None
    with open(path) as f:
        for line in f:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            ts = [t for _, t in o.get("t", [])]
            if not ts:
                continue
            if last is not None and ts[0] - last > gap_ms:
                pieces.append(cur)
                cur = []
            n = o.get("n", {})
            cur.append((n.get("tok", 0), n.get("drf", 0), n.get("acc", 0)))
            last = ts[-1]
    if cur:
        pieces.append(cur)
    gen = [p for p in pieces if sum(1 for x in p if x[1] > 0) >= min_lines]
    return dict(zip(names, gen))


def replay_counts(lines):
    """per line, the kept tokens the line's main pass replays (see the module's doc)."""
    out = [0]
    for tok, drf, acc in lines[:-1]:
        if 2 <= tok <= 4:
            out.append(1 + acc if drf > 0 else tok)
        else:
            out.append(0)
    return out


def read_tsv(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fit(xs, ys):
    if len(set(xs)) < 2:
        return float("nan"), float("nan")
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    return my - b * mx, b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--res", required=True)
    ap.add_argument("--names", default="d0p1,d0p2,d0s,d4096p1,d4096p2,d4096s")
    ap.add_argument("--skip", type=int, default=3)
    a = ap.parse_args()
    names = a.names.split(",")
    req = read_requests(os.path.join(a.out, "requests.csv"))
    loads_all = sorted({l for l, _ in req})
    P = print

    # 1. the replies
    P("## 1. The replies\n")
    rows = []
    for n in names:
        ids = collections.OrderedDict()
        for l in loads_all:
            r = req.get((l, n))
            if r:
                ids.setdefault(r["ids_md5"], []).append(l)
        dr = sorted({(req[(l, n)]["draft_n"], req[(l, n)]["draft_accepted"]) for l in loads_all if (l, n) in req})
        rows.append([n, str(sum(len(v) for v in ids.values())), str(len(ids)),
                     "; ".join(f"`{k[:8]}` {len(v)} loads" for k, v in ids.items()),
                     "; ".join(f"{d} / {c}" for d, c in dr)])
    table(["Request", "Loads", "Different replies", "Token ids (md5) by loads", "Drafted / accepted"], rows)

    # 2. the step without a profiler
    P("## 2. The step without a profiler, ms (the server's generation time over its steps)\n")
    rows = []
    for n in names:
        vals = {}
        for arm, ls in list(ARMS.items()) + [("hpre", HOST["pre"]), ("hrsr", HOST["rsr"])]:
            v = []
            for l in ls:
                r = req.get((l, n))
                if r:
                    steps = int(r["gen_n"]) - int(r["draft_accepted"] or 0)
                    ms = float(r["gen_ms"]) / steps
                    v.append(ms)
                    keep("step", n, n, l, "ms_a_step", f"{ms:.3f}")
            vals[arm] = v
        d, sp, c = cls(vals["pre"], vals["rsr"])
        dh, sph, ch = cls(vals["hpre"], vals["hrsr"])
        rows.append([n, ", ".join(fmt(x) for x in vals["pre"]), ", ".join(fmt(x) for x in vals["rsr"]),
                     f"{d:+.2f}", fmt(sp), c, ", ".join(fmt(x) for x in vals["hpre"]),
                     ", ".join(fmt(x) for x in vals["hrsr"]), f"{dh:+.2f}", fmt(sph), ch])
    table(["Request", "pre1, pre2", "rsr1, rsr2", "rsr − pre", "spread", "class", "hpre1, hpre2 (host profile)",
           "hrsr1, hrsr2", "hrsr − hpre", "spread", "class"], rows)

    # 3. the step split
    P(f"## 3. The step split (host profile), ms, the mean over each request's generation steps from step {a.skip} on\n")
    parts = [("step", "step_ms"), ("verify pass: span", "verify_span_ms"), ("verify pass: GPU time, nine cards",
             "verify_gpu_ms"), ("verify pass: the rest of its span", "verify_rest_ms")]
    split = {l: read_tsv(os.path.join(a.res, "split", f"{l}.tsv")) for ls in HOST.values() for l in ls}
    for n in names:
        rows = []
        cols = {}
        for arm, ls in HOST.items():
            for l in ls:
                st = [x for x in split[l] if x["request"] == n and int(x["i"]) >= a.skip]
                if not st:
                    continue
                m = {k: statistics.mean(float(x[c]) for x in st) for k, c in parts}
                m["the draft's part (step − verify span)"] = m["step"] - m["verify pass: span"]
                m["steps"] = len(st)
                cols[l] = m
                for k, v in m.items():
                    keep("split", n, n, l, k, f"{v:.3f}")
        if not cols:
            continue
        keys = [k for k, _ in parts] + ["the draft's part (step − verify span)"]
        for k in keys:
            pv = [cols[l][k] for l in HOST["pre"] if l in cols]
            rv = [cols[l][k] for l in HOST["rsr"] if l in cols]
            d, sp, c = cls(pv, rv)
            rows.append([k, ", ".join(fmt(x) for x in pv), ", ".join(fmt(x) for x in rv), f"{d:+.2f}", fmt(sp), c])
        rows.append(["steps", ", ".join(str(cols[l]["steps"]) for l in HOST["pre"] if l in cols),
                     ", ".join(str(cols[l]["steps"]) for l in HOST["rsr"] if l in cols), "", "", ""])
        P(f"**{n}**\n")
        table(["Part", "hpre1, hpre2", "hrsr1, hrsr2", "rsr − pre", "spread", "class"], rows)

    # 4. the verify pass by where its GPU time goes
    P("## 4. The verify pass by where its GPU time goes (group profile, typical passes), ms a pass, every card\n")
    for n in names:
        acc = {}
        for arm, ls in GROUP.items():
            for l in ls:
                rs = read_tsv(os.path.join(a.res, "verify", l, n, "accounting.tsv"))
                if not rs:
                    continue
                d = collections.OrderedDict()
                for r in rs:
                    d[r["where"]] = d.get(r["where"], 0.0) + float(r["ms_per_pass"])
                d["the pass"] = sum(v for k, v in d.items())
                acc[l] = (d, rs[0]["passes"])
        if not acc:
            continue
        keys = list(next(iter(acc.values()))[0].keys())
        rows = []
        for k in keys:
            pv = [acc[l][0].get(k, 0.0) for l in GROUP["pre"] if l in acc]
            rv = [acc[l][0].get(k, 0.0) for l in GROUP["rsr"] if l in acc]
            if max(pv + rv) < 0.005:
                continue
            d, sp, c = cls(pv, rv)
            rows.append([k, ", ".join(fmt(x) for x in pv), ", ".join(fmt(x) for x in rv), f"{d:+.2f}", fmt(sp), c])
            for l, v in zip([l for l in GROUP["pre"] if l in acc] + [l for l in GROUP["rsr"] if l in acc], pv + rv):
                keep("buckets", n, n, l, k, f"{v:.3f}")
        rows.append(["typical passes", ", ".join(acc[l][1] for l in GROUP["pre"] if l in acc),
                     ", ".join(acc[l][1] for l in GROUP["rsr"] if l in acc), "", "", ""])
        P(f"**{n}**\n")
        table(["Where", "gpre1, gpre2", "grsr1, grsr2", "rsr − pre", "spread", "class"], rows)

    # 5. the launch groups that differ
    P("## 5. Launch groups whose time differs, ms a pass (group profile, typical passes, every card; mean of the two "
      "loads of each arm; groups a pass in parentheses)\n")
    for n in names:
        lab = {}
        for arm, ls in GROUP.items():
            per = collections.defaultdict(list)
            for l in ls:
                rs = read_tsv(os.path.join(a.res, "verify", l, n, "labels.tsv"))
                one = collections.defaultdict(lambda: [0.0, 0.0])
                for r in rs:
                    one[r["label"]][0] += float(r["ms_per_pass"])
                    one[r["label"]][1] += float(r["groups_per_pass"])
                for k, v in one.items():
                    per[k].append(v)
            lab[arm] = {k: (statistics.mean(x[0] for x in v), statistics.mean(x[1] for x in v), len(v))
                        for k, v in per.items()}
        if not lab["pre"] and not lab["rsr"]:
            continue
        keys = set(lab["pre"]) | set(lab["rsr"])
        diff = []
        for k in keys:
            p = lab["pre"].get(k, (0.0, 0.0, 0))
            r = lab["rsr"].get(k, (0.0, 0.0, 0))
            diff.append((r[0] - p[0], k, p, r))
        diff.sort(key=lambda x: -abs(x[0]))
        rows = []
        for d, k, p, r in diff:
            if abs(d) < 0.02 and not (p[2] == 0 or r[2] == 0) or max(p[0], r[0]) < 0.005:
                continue
            rows.append(["`" + k[:120] + "`", f"{fmt(p[0], 3)} ({p[1]:.0f})" if p[2] else "–",
                         f"{fmt(r[0], 3)} ({r[1]:.0f})" if r[2] else "–", f"{d:+.3f}"])
            keep("labels", n, n, "pre", k, f"{p[0]:.4f}")
            keep("labels", n, n, "rsr", k, f"{r[0]:.4f}")
        tot = sum(x[0] for x in diff)
        rows.append(["**every launch group**", f"**{sum(v[0] for v in lab['pre'].values()):.2f}**",
                     f"**{sum(v[0] for v in lab['rsr'].values()):.2f}**", f"**{tot:+.2f}**"])
        P(f"**{n}** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)\n")
        table(["Launch group", "pre", "rsr", "rsr − pre"], rows)

    # 6. by the tokens a pass replays
    P("## 6. By the kept tokens a pass replays (the step trace's count from the step before)\n")
    traces = {l: trace_pieces(os.path.join(a.out, f"st-{l}.jsonl"), names) for ls in HOST.values() for l in ls}
    for n in names:
        rows, fits = [], []
        by = collections.defaultdict(lambda: collections.defaultdict(list))
        notes = []
        for arm in ("pre", "rsr"):
            for hl, gl in zip(HOST[arm], GROUP[arm]):
                lines = traces.get(hl, {}).get(n)
                if not lines:
                    notes.append(f"{hl}: no trace piece")
                    continue
                rc = replay_counts(lines)
                st = [x for x in split[hl] if x["request"] == n]
                k = len(st)
                if k + 1 > len(lines):
                    notes.append(f"{hl}: {k} steps, {len(lines)} trace lines")
                    continue
                al = rc[len(lines) - 1 - k: len(lines) - 1]
                toks = [t for t, _, _ in lines[len(lines) - 1 - k: len(lines) - 1]]
                notes.append(f"{hl}: {k} steps matched to the trace's last lines but one, {sum(1 for t in toks if t == 4)} "
                             f"of them verify batches of 4 tokens")
                xs, ys = [], []
                for x, r in zip(st, al):
                    if int(x["i"]) < a.skip:
                        continue
                    by[arm][("host", r)].append(float(x["verify_gpu_ms"]))
                    xs.append(r)
                    ys.append(float(x["verify_gpu_ms"]))
                c0, c1 = fit(xs, ys)
                fits.append([hl, "verify pass GPU time (host profile)", fmt(c0), fmt(c1, 3), str(len(xs))])
                keep("fit", n, n, hl, "verify_gpu_ms_per_replayed_token", f"{c1:.4f}")
                pt = read_tsv(os.path.join(a.res, "passes", f"{gl}-{n}.tsv"))
                gs = [x for x in pt if x["kind"] == "step"]
                if len(gs) != k:
                    notes.append(f"{gl}: {len(gs)} steps against {hl}'s {k}: not matched")
                    continue
                xs, ys, zs = [], [], []
                for x, r in zip(gs, al):
                    if int(x["step"]) < a.skip:
                        continue
                    by[arm][("gdn", r)].append(float(x["gdn_ms"]))
                    by[arm][("conv+rs", r)].append(float(x["conv_ms"]) + float(x["qknorm_ms"]) + float(x["rs_ms"]))
                    by[arm][("pass", r)].append(float(x["pass_ms"]))
                    xs.append(r)
                    ys.append(float(x["gdn_ms"]))
                    zs.append(float(x["pass_ms"]))
                c0, c1 = fit(xs, ys)
                fits.append([gl, "GATED_DELTA_NET (group profile)", fmt(c0), fmt(c1, 3), str(len(xs))])
                keep("fit", n, n, gl, "gdn_ms_per_replayed_token", f"{c1:.4f}")
                c0, c1 = fit(xs, zs)
                fits.append([gl, "the pass (group profile)", fmt(c0), fmt(c1, 3), str(len(xs))])
                keep("fit", n, n, gl, "pass_ms_per_replayed_token", f"{c1:.4f}")
        if not by:
            continue
        for r in range(0, 5):
            row = [str(r)]
            for arm in ("pre", "rsr"):
                for what in ("host", "gdn", "conv+rs", "pass"):
                    v = by[arm].get((what, r), [])
                    row.append(f"{statistics.mean(v):.2f} ({len(v)})" if v else "–")
                    if v:
                        keep("by_replay", n, n, arm, f"{what}:{r}", f"{statistics.mean(v):.4f}")
            rows.append(row)
        P(f"**{n}** (" + "; ".join(notes) + ")\n")
        table(["Replayed tokens", "pre: verify GPU (host), ms (steps)", "pre: GATED_DELTA_NET (group)",
               "pre: conv, q/k norms, state rows (group)", "pre: the pass (group)", "rsr: verify GPU (host)",
               "rsr: GATED_DELTA_NET (group)", "rsr: conv, q/k norms, state rows (group)", "rsr: the pass (group)"], rows)
        table(["Load", "What", "ms at 0 replayed tokens (fit)", "ms a replayed token (fit)", "steps"], fits)

    # 7. the typical verify pass by kernel kind (pass_table.py's groups)
    P("## 7. The typical verify pass by kernel kind (pass_table.py's groups), ms a pass, every card, the mean over "
      "verify_parts.py's typical steps\n")
    kinds = [("gdn_ms", "GATED_DELTA_NET (recurrence, fused copies)"), ("conv_ms", "short convolution, conv-state write"),
             ("qknorm_ms", "q and k normalization (upstream's)"), ("rs_ms", "other recurrent-state rows"),
             ("other_ms", "everything else"), ("pass_ms", "the pass"), ("gdn_groups", "GATED_DELTA_NET launch groups"),
             ("groups", "launch groups")]
    for n in names:
        m = {}
        for arm, ls in GROUP.items():
            for l in ls:
                pt = [x for x in read_tsv(os.path.join(a.res, "passes", f"{l}-{n}.tsv"))
                      if x["kind"] == "step" and x["typical"] == "1"]
                if pt:
                    m[l] = ({k: statistics.mean(float(x[k]) for x in pt) for k, _ in kinds}, len(pt))
        if not m:
            continue
        rows = []
        for k, what in kinds:
            pv = [m[l][0][k] for l in GROUP["pre"] if l in m]
            rv = [m[l][0][k] for l in GROUP["rsr"] if l in m]
            d, sp, c = cls(pv, rv)
            nd = 0 if k.endswith("groups") else 2
            rows.append([what, ", ".join(fmt(x, nd) for x in pv), ", ".join(fmt(x, nd) for x in rv), f"{d:+.{nd}f}",
                         fmt(sp, nd), c if not k.endswith("groups") else ""])
            for l in [l for l in GROUP["pre"] if l in m] + [l for l in GROUP["rsr"] if l in m]:
                keep("kinds", n, n, l, k, f"{m[l][0][k]:.4f}")
        rows.append(["typical passes", ", ".join(str(m[l][1]) for l in GROUP["pre"] if l in m),
                     ", ".join(str(m[l][1]) for l in GROUP["rsr"] if l in m), "", "", ""])
        P(f"**{n}**\n")
        table(["Kind", "gpre1, gpre2", "grsr1, grsr2", "rsr − pre", "spread", "class"], rows)

    with open(os.path.join(a.res, "compare.tsv"), "w") as f:
        f.write("table\tdepth\trequest\tload\tname\tvalue\n")
        for t in TSV:
            f.write("\t".join(str(x) for x in t) + "\n")


if __name__ == "__main__":
    main()
