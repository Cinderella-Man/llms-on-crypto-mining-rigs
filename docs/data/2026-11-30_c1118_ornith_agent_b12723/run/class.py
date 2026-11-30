#!/usr/bin/env python3
"""class.py AGENT_TSV WORK_TSV DECODE_MD GAP_DIR ARM BASE: the class of row 26's candidate run (C1118, gate 26).

One run of the candidate (ARM, upstream b12723 merged into v5) against one run of the control (BASE, the same started
command on pascal-p106-v5-cand-b12674 eee615cdb), both on one rig and boot, the engine's path the only difference in
the started command. One run of each gives neither a spread of its own, so the band is the largest of:
  - the run-to-run gap: |o5kdpa - o5kdpb|, C1102's two runs of this same started command on eee615cdb (one rig, one
    boot, 2026-11-25), read per measure from GAP_DIR (docs/data/2026-11-25_c1102_kdp_agent: agent.tsv, work.tsv,
    decode.md);
  - FLOOR (default 1 %) of the control's value.
A measure is a gain or a loss only where ARM differs from BASE by more than the band, else negligible. The rule was
fixed and pushed before ARM's tasks ended.
Measures (row 12d's ten, with Ornith's decode step): agent_tables.py's time columns (AGENT_TSV); the ms a decode step at
the runs' shared mix of contexts from decode_by_context.py (DECODE_MD, its "same mix" table; C1102's at its four runs'
mix); the work counts of report.py work (WORK_TSV: prompt tokens read and reply tokens re-read a task, the longest
first-token wait). Minutes, seconds, ms and work counts are better lower, tokens a second higher. Prints a TSV.
Python 3's standard library only.
"""
import csv
import os
import sys

agent_tsv, work_tsv, decode_md, gap_dir, arm, base = sys.argv[1:7]
G1, G2 = "o5kdpa", "o5kdpb"
floor = float(os.environ.get("FLOOR", "1")) / 100


def rows(path):
    return {r["arm"]: r for r in csv.DictReader(open(path), delimiter="\t")}


def same_mix(path):  # run -> ms a token at the same mix
    out, on = {}, False
    for line in open(path):
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells and cells[0] == "run" and len(cells) > 1 and cells[1] == "ms a token at the same mix":
            on = True
            continue
        if on and len(cells) == 3 and cells[0] not in ("", "---") and not cells[0].startswith("-"):
            try:
                out[cells[0]] = float(cells[1])
            except ValueError:
                pass
    return out


def values(agent, work, dec, r):
    a, w = agent[r], work[r]
    t = int(w["tasks"])
    return [
        ("minutes a task at equal work", float(a["equal_work_min_per_task"]), "lower"),
        ("generation tok/s", float(a["gen_tok_s"]), "higher"),
        ("ms a decode step at the shared mix", dec[r], "lower"),
        ("prompt tok/s", float(a["prompt_tok_s"]), "higher"),
        ("first token median s", float(a["ttft_median_s"]), "lower"),
        ("first token p90 s", float(a["ttft_p90_s"]), "lower"),
        ("first token on a task's first turn, median s", float(a["ttft_turn1_median_s"]), "lower"),
        ("prompt tokens read a task", int(w["prompt_read"]) / t, "lower"),
        ("reply tokens re-read a task", int(w["reread_n"]) / t, "lower"),
        ("longest first-token wait s", float(w["ttft_max_s"]), "lower"),
    ]


agent, work, dec = rows(agent_tsv), rows(work_tsv), same_mix(decode_md)
gagent = rows(os.path.join(gap_dir, "agent.tsv"))
gwork = rows(os.path.join(gap_dir, "work.tsv"))
gdec = same_mix(os.path.join(gap_dir, "decode.md"))
va_, vb_ = values(agent, work, dec, arm), values(agent, work, dec, base)
g1_, g2_ = values(gagent, gwork, gdec, G1), values(gagent, gwork, gdec, G2)
print(f"measure\t{arm}\t{base}\tdiff\tdiff_pct\t{G1}\t{G2}\tgap_{G1}_{G2}\tband\tclass")
for (label, va, better), (_, vb, _), (_, x1, _), (_, x2, _) in zip(va_, vb_, g1_, g2_):
    d, gap = va - vb, abs(x1 - x2)
    band = max(gap, floor * abs(vb))
    if abs(d) <= band:
        cls = "negligible"
    else:
        cls = "gain" if (d < 0) == (better == "lower") else "loss"
    pct = f"{d / vb * 100:+.1f} %" if vb else "—"
    print(f"{label}\t{va:.4g}\t{vb:.4g}\t{d:+.4g}\t{pct}\t{x1:.4g}\t{x2:.4g}\t{gap:.4g}\t{band:.4g}\t{cls}")
