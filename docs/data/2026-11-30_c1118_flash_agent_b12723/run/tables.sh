#!/usr/bin/env bash
# Row 12d (C1118, Q1851): Flash-Next's agent run on the b12723 candidate against the control's two runs, tables and
# class, Python 3's standard library only (python3 -I), from the repository's root:
#   bash docs/data/2026-11-30_c1118_flash_agent_b12723/run/tables.sh CONTROL CAND T
# CONTROL and CAND are the collected agent/ folders of bench/agent_check/preset_agent.sh's report step (res/turns.csv,
# res/attempts.csv, proxy.jsonl, rig/server-<arm>.log, rig/cards.csv, rig/ram_watchdog-<arm>.tsv): CONTROL the run of arms "pre mbd pre2 mbd2" on
# eee615cdb (docs/data/2026-11-28_hop_speedup, "The coding-agent check of the mailbox for decode hops"), CAND the run
# of the one arm mbdnew on the candidate. T is a scratch folder: the combined table folder of agent_tables.py
# (res/, rig/server-<arm>.log, rig_<arm>/cards.csv, proxy.jsonl). Writes this folder's tables and agent/<run>/.
# windows.tsv (this folder) gives each run's first task start and last task end, the rig's local time, from the
# harness's consoles; the busy clocks read the card logs in those windows.
# Runs: mbd and mbd2 are the control (the mailbox arm on eee615cdb), mbdnew the candidate with the same started command;
# pre and pre2 (the preset without the mailbox, same engine and boot) are context rows only.
# The work held fixed in "a task at equal work" is mbd's (REF). The class: run/class.py, the candidate against the mean
# of mbd and mbd2, the band the largest of R227's gap (C912's class.tsv), the control's own gap and 1 %.
set -u
C=${1:?CONTROL} N=${2:?CAND} T=${3:?T}
D=docs/data/2026-11-30_c1118_flash_agent_b12723
K=docs/data/2026-11-24_c912_flash_agent
STEPS_PY=docs/data/2026-11-18_r203_ornith_offsets/run/flash_steps.py
CTRL=(pre mbd pre2 mbd2); ARM=mbdnew; REF=mbd
ALL=("${CTRL[@]}" "$ARM"); CLASSED=(mbd mbd2 "$ARM")
py() { nice -n 19 python3 -I "$@"; }
mkdir -p "$T/res" "$T/rig" "$D/agent"
# one table folder: both runs' rows, server logs, card logs and proxy rows (the tags start with the arm)
py - "$T/res" "$C/res" "$N/res" <<'PY'
import csv, sys
out, dirs = sys.argv[1], sys.argv[2:]
for f in ("turns.csv", "attempts.csv"):
    rows = [r for d in dirs for r in csv.DictReader(open(f"{d}/{f}"))]
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{out}/{f}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
PY
cat "$C/proxy.jsonl" "$N/proxy.jsonl" > "$T/proxy.jsonl"
for a in "${ALL[@]}"; do
  src=$C; [ "$a" = "$ARM" ] && src=$N
  cp "$src/rig/server-$a.log" "$T/rig/server-$a.log"; cp "$src/rig/ram_watchdog-$a.tsv" "$T/rig/ram_watchdog-$a.tsv"
  mkdir -p "$T/rig_$a"; ln -sf "$(cd "$src/rig" && pwd)/cards.csv" "$T/rig_$a/cards.csv"
done
# each run's own turns.csv and attempts.csv (published in agent/<run>/)
py - "$T/res" "$D/agent" "${ALL[@]}" <<'PY'
import csv, os, sys
res, out, arms = sys.argv[1], sys.argv[2], sys.argv[3:]
for f, key in (("turns.csv", "arm"), ("attempts.csv", "file")):
    rows = list(csv.DictReader(open(f"{res}/{f}")))
    for a in arms:
        os.makedirs(f"{out}/{a}", exist_ok=True)
        sel = [r for r in rows if r[key] == a]
        with open(f"{out}/{a}/{f}", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n", extrasaction="ignore")
            w.writeheader()
            w.writerows(sel)
PY
# the runs side by side (the candidate and the control's two runs; pre and pre2 as context), at mbd's work
py bench/agent_check/agent_tables.py "$T" "$REF" "${ALL[@]}" > "$T/agent_tables.console" 2>&1
cp "$T/agent.tsv" "$D/agent.tsv"
named=(); steps=()
for a in "${CLASSED[@]}"; do named+=("$a=$D/agent/$a/turns.csv"); done
for a in "${ALL[@]}"; do steps+=("$a=$T/rig/server-$a.log=$D/agent/$a/turns.csv"); done
py bench/agent_check/report.py work "${named[@]}" --tsv "$D/work.tsv" > "$D/work.md"
py "$STEPS_PY" "${steps[@]}" > "$D/steps.md"
py "$D/run/class.py" "$D/agent.tsv" "$D/work.tsv" "$D/steps.md" "$K/class.tsv" "$ARM" mbd mbd2 > "$D/class.tsv"
# the decode step at one shared mix of contexts (C912's steps_mix.py): the three classed runs, then all five; the
# requests the classed runs read on the same prompt and cached prefix (C854b's same_prompts.py)
{ py $K/run/steps_mix.py "$D/steps.md" "${CLASSED[@]}"; echo; py $K/run/steps_mix.py "$D/steps.md" "${ALL[@]}"; } \
  > "$D/steps_mix.md"
py docs/data/2026-11-18_c854b_p106_check/run/same_prompts.py "${named[@]}" > "$D/same_prompts.md"
# the cards' busy SM clock in each run's window (C854b's busy_clocks.py)
cl=()
while IFS=$'\t' read -r a from to; do
  [ "$a" = run ] && continue
  cl+=("$a=$T/rig_$a/cards.csv" "$from" "$to")
done < "$D/windows.tsv"
py docs/data/2026-11-18_c854b_p106_check/run/busy_clocks.py "${cl[@]}" > "$D/clocks.tsv"
# the host's memory in each run (the harness's RAM watchdog log, a row every second): swap at the start and its
# highest, the lowest MemAvailable, the largest swap-out in the watchdog's 10-second window
mw=(); for a in "${ALL[@]}"; do mw+=("$a=$T/rig/ram_watchdog-$a.tsv"); done
py - "${mw[@]}" > "$D/memory.tsv" <<'PY2'
import sys
print("run\tseconds\tswap_start_mib\tswap_highest_mib\tlowest_memavailable_mib\thighest_swapout_10s_mib")
for arg in sys.argv[1:]:
    name, path = arg.split("=", 1)
    v = [l.rstrip("\n").split("\t") for l in open(path) if l[:1].isdigit()]
    v = [(int(r[0]), float(r[1]), float(r[4]), float(r[5])) for r in v if len(r) >= 6]
    print(f"{name}\t{v[-1][0] - v[0][0]}\t{v[0][2]:.0f}\t{max(x[2] for x in v):.0f}\t{min(x[1] for x in v):.0f}\t"
          f"{max(x[3] for x in v):.0f}")
PY2
# the tasks that ran to a cap (12 minutes or the turn cap) in any of the three classed runs, and the same without them
py - "${CLASSED[@]/#/$D/agent/}" > "$D/capped.tsv" <<'PY'
import csv, sys
print("run\ttask\tcap\twall_s\tturns\tpassed")
for d in sys.argv[1:]:
    for a in csv.DictReader(open(f"{d}/attempts.csv")):
        if a["runaway_kind"] in ("time", "turns"):
            print(f"{a['file']}\t{a['task_id']}\t{a['runaway_kind']}\t{a['wall_s']}\t{a['turns']}\t{a['pass']}")
PY
CAPPED=$(tail -n +2 "$D/capped.tsv" | cut -f 2 | sort -u | paste -sd,)
rm -f "$D"/agent_nocap.tsv "$D"/work_nocap.* "$D"/steps_nocap.md "$D"/class_nocap.tsv
if [ -n "$CAPPED" ]; then
  SKIP_TASKS=$CAPPED OUT_TAG=_nocap py bench/agent_check/agent_tables.py "$T" "$REF" "${ALL[@]}" \
    > "$T/agent_tables_nocap.console" 2>&1
  cp "$T/agent_nocap.tsv" "$D/agent_nocap.tsv"
  nc=(); ns=()
  for a in "${CLASSED[@]}"; do
    mkdir -p "$T/nocap/$a"
    CAPPED=$CAPPED py - "$D/agent/$a/turns.csv" "$T/nocap/$a/turns.csv" <<'PY'
import csv, os, sys
skip = set(os.environ["CAPPED"].split(","))
rows = list(csv.DictReader(open(sys.argv[1])))
with open(sys.argv[2], "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(r for r in rows if r["task_id"] not in skip)
PY
    nc+=("$a=$T/nocap/$a/turns.csv"); ns+=("$a=$T/rig/server-$a.log=$T/nocap/$a/turns.csv")
  done
  py bench/agent_check/report.py work "${nc[@]}" --tsv "$D/work_nocap.tsv" > "$D/work_nocap.md"
  py "$STEPS_PY" "${ns[@]}" > "$D/steps_nocap.md"
  py "$D/run/class.py" "$D/agent_nocap.tsv" "$D/work_nocap.tsv" "$D/steps_nocap.md" "$K/class.tsv" "$ARM" mbd mbd2 \
    > "$D/class_nocap.tsv"
fi
# graph reallocations, and the tokens each server sampled while the tool-call grammar applied (C1080, Q1813)
ra=(); for a in "${CLASSED[@]}"; do ra+=("$a=$T/rig/server-$a.log"); done
py scripts/realloc_counts.py "${ra[@]}" > "$D/reallocs.tsv"
py - "${ra[@]}" > "$D/grammar.tsv" <<'PY'
import re, sys
print("run\trequests\ttokens_sampled\twhile_grammar_applied\trequests_without_grammar\trejected")
pat = re.compile(r"sampling =\s+(\d+) tokens, \d+ drawn on the device, (\d+) while the grammar applied, (\d+) rejected")
for arg in sys.argv[1:]:
    name, log = arg.split("=", 1)
    n = tok = gram = none = rej = 0
    for ln in open(log, errors="replace"):
        m = pat.search(ln)
        if m:
            a, g, j = map(int, m.groups())
            n += 1; tok += a; gram += g; none += g == 0; rej += j
    print(f"{name}\t{n}\t{tok}\t{gram}\t{none}\t{rej}")
PY
echo "tables: $D (capped: ${CAPPED:-none})"
