#!/usr/bin/env python3
"""class.py AGENT_TSV WORK_TSV STEPS_MD R227_CLASS_TSV ARM BASE1 BASE2: the class of row 12d's candidate run (C1118).

One run of the candidate (ARM, upstream b12723 merged into v5) against two runs of the control (BASE1 and BASE2, the
same started command on pascal-p106-v5-cand-b12674 eee615cdb), all three on one rig and boot, the engine's path the
only difference in the started command. The control's value is the mean of its two runs. The band is the largest of:
  - R227's gap: the gap between R227's two runs of the v5 preset's line (t1400a and t1400b), read per measure from
    C912's class.tsv (column gap_t1400a_t1400b), the band rows 12a and C912 used;
  - the control's own gap: |BASE1 - BASE2|, two runs of one command on this rig and boot;
  - FLOOR (default 1 %) of the control's mean.
A measure is a gain or a loss only where ARM differs from the control's mean by more than the band, else negligible.
ARM's difference from each control run is printed too. The rule was fixed and pushed before ARM's tasks ended;
the comparison's tolerance (1e-9) was added after: without it a difference equal to the band at the inputs'
precision (two decimals) could print as a loss through floating-point rounding.
Measures: C912's ten. agent_tables.py's time columns (AGENT_TSV), the work counts of report.py work (WORK_TSV: prompt
tokens read and reply tokens re-read a task, the longest first-token wait) and the ms a decode step over all requests
of flash_steps.py (STEPS_MD, its `all` rows). Minutes, seconds, ms and work counts are better lower, tokens a second
higher. Prints a TSV. Python 3's standard library only.
"""
import csv
import os
import sys

agent_tsv, work_tsv, steps_md, r227_tsv, arm, b1, b2 = sys.argv[1:8]
runs = (arm, b1, b2)
floor = float(os.environ.get("FLOOR", "1")) / 100
agent = {r["arm"]: r for r in csv.DictReader(open(agent_tsv), delimiter="\t")}
work = {r["arm"]: r for r in csv.DictReader(open(work_tsv), delimiter="\t")}
r227 = {r["measure"]: float(r["gap_t1400a_t1400b"]) for r in csv.DictReader(open(r227_tsv), delimiter="\t")}
steps = {}
for line in open(steps_md):
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    if len(cells) == 9 and cells[1] == "all":
        steps[cells[0]] = float(cells[8])

value = {}
for r in runs:
    a, w = agent[r], work[r]
    t = int(w["tasks"])
    value[r] = [
        ("minutes a task at equal work", float(a["equal_work_min_per_task"]), "lower"),
        ("generation tok/s", float(a["gen_tok_s"]), "higher"),
        ("ms a decode step, all requests", steps[r], "lower"),
        ("prompt tok/s", float(a["prompt_tok_s"]), "higher"),
        ("first token median s", float(a["ttft_median_s"]), "lower"),
        ("first token p90 s", float(a["ttft_p90_s"]), "lower"),
        ("first token on a task's first turn, median s", float(a["ttft_turn1_median_s"]), "lower"),
        ("prompt tokens read a task", int(w["prompt_read"]) / t, "lower"),
        ("reply tokens re-read a task", int(w["reread_n"]) / t, "lower"),
        ("longest first-token wait s", float(w["ttft_max_s"]), "lower"),
    ]
print(f"measure\t{arm}\t{b1}\t{b2}\tcontrol_mean\tdiff\tdiff_pct\tdiff_{b1}\tdiff_{b2}\tgap_r227\tgap_{b1}_{b2}\tband\tclass")
for i, (label, _, better) in enumerate(value[arm]):
    va, x1, x2 = (value[r][i][1] for r in runs)
    vb = (x1 + x2) / 2
    d, own = va - vb, abs(x1 - x2)
    band = max(r227[label], own, floor * abs(vb))
    if abs(d) <= band + 1e-9 * max(1.0, abs(vb)):  # a tie at the inputs' precision is not more than the band
        cls = "negligible"
    else:
        cls = "gain" if (d < 0) == (better == "lower") else "loss"
    pct = f"{d / vb * 100:+.1f} %" if vb else "—"
    print(f"{label}\t{va:.4g}\t{x1:.4g}\t{x2:.4g}\t{vb:.4g}\t{d:+.4g}\t{pct}\t{va - x1:+.4g}\t{va - x2:+.4g}\t"
          f"{r227[label]:.4g}\t{own:.4g}\t{band:.4g}\t{cls}")
