#!/usr/bin/env bash
# C1118 gate 26 (Q1851), the tables, standard library only (python3 -I), from the repository root:
#   bash docs/data/2026-11-30_c1118_ornith_agent_b12723/run/tables.sh TABLES ARM...
# ARM... are this folder's runs in the order they ran: o5new (the b12723 candidate caf27fdae), o5ref (the control
# eee615cdb). C1102's tables (docs/data/2026-11-25_c1102_kdp_agent/run/tables.sh) for these runs, plus the class
# (run/class.py) once both runs are in. TABLES holds
#   res/turns.csv, res/attempts.csv   the rows of v3ka (the equal-work reference) and each ARM
#   rig/server-<arm>.log              each ARM's server log
#   rig_<arm>/{meminfo.log,cards.csv} each ARM's lines of the rig's meminfo.log (from its server's start) and card log
#   rig_<arm>/window                  one line "FROM|TO" ("YYYY-MM-DD HH:MM:SS"): the arm's first request (the driver's
#                                     "client reaches" line) and its last task's end, in the rig's local time
# and writes its tables there. The per-request tables come from the published agent/<arm>/turns.csv.
set -u
T=${1:?}; shift; ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || { echo "no arm"; exit 2; }
D=docs/data/2026-11-30_c1118_ornith_agent_b12723
C854=docs/data/2026-11-18_c854b_p106_check
py() { nice -n 19 python3 -I "$@"; }
py bench/agent_check/agent_tables.py "$T" v3ka "${ARMS[@]}" > "$T/agent_tables.out" 2>&1   # agent.tsv
turns=(); logs=(); clocks=(); cards=()
for a in "${ARMS[@]}"; do
  turns+=("$a=$D/agent/$a/turns.csv")
  logs+=("$a=$T/rig/server-$a.log")
  IFS='|' read -r from to < "$T/rig_$a/window"
  clocks+=("$a=$T/rig_$a/cards.csv" "$from" "$to")
  cards+=("$a=$T/rig_$a/cards.csv=$from=$to")
  py scripts/realloc_counts.py --requests "$a=$T/rig/server-$a.log" > "$T/${a}_requests_reallocs.tsv"
done
: > "$T/host.tsv"
for a in "${ARMS[@]}"; do
  py $C854/run/host_cards.py "$T/rig_$a" "C1118-$a" "$a" | { [ -s "$T/host.tsv" ] && tail -n 1 || cat; } >> "$T/host.tsv"
done
py scripts/realloc_counts.py "${logs[@]}" > "$T/reallocs.tsv"
py $C854/run/busy_clocks.py "${clocks[@]}" > "$T/clocks.tsv"
# the work (C852): prompt tokens read, reply tokens read again and their prompt seconds, the longest first-token wait
py bench/agent_check/report.py work "${turns[@]}" --tsv "$T/work.tsv" > "$T/work.md"
# the requests read on the same prompt in every run here
py $C854/run/same_prompts.py "${turns[@]}" > "$T/same_prompts.md"
# generation by the context it ran at, and at the runs' shared mix
py $C854/run/decode_by_context.py "${turns[@]}" > "$T/decode.md"
# each card's highest power, samples above 80 W and busy memory clock over each run's tasks
py docs/data/2026-11-18_r203_ornith_offsets/run/flash_cards.py cards "${cards[@]}" > "$T/cards.md"
# the class (run/class.py, fixed before the candidate's tasks ended): the candidate against the control
if [ ${#ARMS[@]} -ge 2 ]; then
  py $D/run/class.py "$T/agent.tsv" "$T/work.tsv" "$T/decode.md" docs/data/2026-11-25_c1102_kdp_agent \
    "${ARMS[0]}" "${ARMS[1]}" > "$T/class.tsv"
fi
# the tasks that ran to a cap (12 minutes or the turn cap) in any run here, and the same tables and class without them
# (C912's and row 12d's second view; added after the runs, the gate stays the class over all 12 tasks)
py - "${ARMS[@]/#/$D/agent/}" > "$T/capped.tsv" <<'PY'
import csv, sys
print("run\ttask\tcap\twall_s\tturns\tpassed")
for d in sys.argv[1:]:
    for a in csv.DictReader(open(f"{d}/attempts.csv")):
        if a["runaway_kind"] in ("time", "turns"):
            print(f"{a['file']}\t{a['task_id']}\t{a['runaway_kind']}\t{a['wall_s']}\t{a['turns']}\t{a['pass']}")
PY
CAPPED=$(tail -n +2 "$T/capped.tsv" | cut -f 2 | sort -u | paste -sd,)
rm -f "$T"/agent_nocap.tsv "$T"/work_nocap.* "$T"/decode_nocap.md "$T"/class_nocap.tsv
if [ -n "$CAPPED" ] && [ ${#ARMS[@]} -ge 2 ]; then
  SKIP_TASKS=$CAPPED OUT_TAG=_nocap py bench/agent_check/agent_tables.py "$T" v3ka "${ARMS[@]}" \
    > "$T/agent_tables_nocap.out" 2>&1
  nc=()
  for a in "${ARMS[@]}"; do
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
    nc+=("$a=$T/nocap/$a/turns.csv")
  done
  py bench/agent_check/report.py work "${nc[@]}" --tsv "$T/work_nocap.tsv" > "$T/work_nocap.md"
  py $C854/run/decode_by_context.py "${nc[@]}" > "$T/decode_nocap.md"
  py $D/run/class.py "$T/agent_nocap.tsv" "$T/work_nocap.tsv" "$T/decode_nocap.md" docs/data/2026-11-25_c1102_kdp_agent \
    "${ARMS[0]}" "${ARMS[1]}" > "$T/class_nocap.tsv"
fi
