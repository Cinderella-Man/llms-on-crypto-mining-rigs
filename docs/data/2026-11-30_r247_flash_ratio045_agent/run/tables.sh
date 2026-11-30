#!/usr/bin/env bash
# R247 (Q1935): the agent check's tables, from the repository's root, standard library only:
#   bash docs/data/2026-11-30_r247_flash_ratio045_agent/run/tables.sh OUT TABLES
# OUT is the check's collected agent/ folder (preset_agent.sh's report step: res/turns.csv, res/attempts.csv, rig/ with
# the server logs and the card log, proxy.jsonl); TABLES a folder for the tables. The runs in the order they ran:
# pre (the preset, _MIN_RATIO 0.45), c05 (the same with 0.5), pre2, c052. The work held fixed for "a task at equal work"
# is pre's (agent_tables.py's REF, as in the earlier agent checks). Classed: the preset (pre, pre2) against 0.5
# (c05, c052), so a loss here is a loss of 0.45.
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
D=docs/data/2026-11-30_r247_flash_ratio045_agent
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
py bench/agent_check/agent_tables.py "$OUT" pre pre c05 pre2 c052 > "$T/agent_tables.console" 2>&1
cp "$OUT/agent.tsv" "$T/agent.tsv"
py bench/agent_check/class_arms.py "$OUT/agent.tsv" pre=pre,pre2 c05=c05,c052 > "$T/classes.tsv"
# diagnostics, the same class: the task that ran to its turn cap in pre2 left out of every run; and 0.5's work (c05's)
# held fixed instead of pre's
SKIP_TASKS=bugfix-javascript-complex-numbers OUT_TAG=_skip_runaway \
  py bench/agent_check/agent_tables.py "$OUT" pre pre c05 pre2 c052 > "$T/agent_tables_skip_runaway.console" 2>&1
OUT_TAG=_ref_c05 py bench/agent_check/agent_tables.py "$OUT" c05 pre c05 pre2 c052 > "$T/agent_tables_ref_c05.console" 2>&1
for t in skip_runaway ref_c05; do
  cp "$OUT/agent_$t.tsv" "$T/agent_$t.tsv"
  py bench/agent_check/class_arms.py "$T/agent_$t.tsv" pre=pre,pre2 c05=c05,c052 > "$T/classes_$t.tsv"
done
args=()
for r in pre c05 pre2 c052; do args+=("$r=$OUT/rig/server-$r.log=$OUT/res/turns.csv"); done
py $D/run/steps_ratio.py "$T/steps_ratio.md" "$T/classes_steps.tsv" pre=pre,pre2 c05=c05,c052 "${args[@]}"
# the tasks that ran to a cap (the 12-minute cap or the turn cap) in any run
py - "$OUT/res/attempts.csv" > "$T/capped.tsv" <<'PY'
import csv, sys
print("run\ttask\tcap\twall_s\tturns\tpassed")
for a in csv.DictReader(open(sys.argv[1])):
    if a.get("runaway_kind") in ("time", "turns"):
        print(f"{a['file']}\t{a['task_id']}\t{a['runaway_kind']}\t{a['wall_s']}\t{a['turns']}\t{a['pass']}")
PY
# prompt reading by the turn's new tokens (C1175's buckets): turns, tokens, seconds, ms a token per run. _MIN_RATIO acts
# only on calls of 8 tokens or fewer and no prompt micro-batch is that small, so a difference in the session's prompt
# tok/s that these buckets do not show comes from the mix of prompt sizes each run read
py - "$OUT/res/turns.csv" pre c05 pre2 c052 > "$T/prompt_buckets.tsv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["attempt"] == "1" and r.get("prompt_ms")]
edges = [(0, 599, "under 600"), (600, 1023, "600-1,023"), (1024, 1999, "1,024-1,999"), (2000, 10**9, "2,000+"),
         (0, 10**9, "all turns")]
print("run\tbucket\tturns\tnew_tokens\tprompt_s\tms_a_token")
for run in sys.argv[2:]:
    mine = [r for r in rows if r["arm"] == run]
    for lo, hi, b in edges:
        sel = [r for r in mine if lo <= int(r["prompt_n"]) <= hi]
        tok, s = sum(int(r["prompt_n"]) for r in sel), sum(float(r["prompt_ms"]) for r in sel) / 1000
        print(f"{run}\t{b}\t{len(sel)}\t{tok}\t{s:.2f}\t{(s * 1000 / tok if tok else 0):.3f}")
PY
# the same prompts: turns that read the same new tokens on the same cached prefix length in all four runs (a task's
# first turn, and later turns while the replies were alike), matched on (task, turn, new tokens, cached tokens); per
# run their count, new tokens and prompt seconds, and the preset's class against 0.5 on those seconds by the release
# check's rule (better lower)
py - "$OUT/res/turns.csv" pre,pre2 c05,c052 > "$T/same_prompts.tsv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["attempt"] == "1" and r.get("prompt_ms")]
arm, base = sys.argv[2].split(","), sys.argv[3].split(",")
runs = arm + base
key = lambda r: (r["task_id"], r["turn"], r["prompt_n"], r["cache_n"])
by = {run: {} for run in runs}
for r in rows:
    if r["arm"] in by:
        by[r["arm"]].setdefault(key(r), []).append(float(r["prompt_ms"]))
common = set.intersection(*(set(k for k, v in by[run].items() if len(v) == 1) for run in runs))
first = sum(1 for k in common if k[1] == "1")
print("run\tturns\tfirst_turns\tnew_tokens\tprompt_s\tms_a_token")
s = {}
for run in runs:
    tok = sum(int(k[2]) for k in common)
    s[run] = sum(by[run][k][0] for k in common) / 1000
    print(f"{run}\t{len(common)}\t{first}\t{tok}\t{s[run]:.2f}\t{s[run] * 1000 / tok:.3f}")
am, bm = sum(s[r] for r in arm) / len(arm), sum(s[r] for r in base) / len(base)
sa, sb = max(s[r] for r in arm) - min(s[r] for r in arm), max(s[r] for r in base) - min(s[r] for r in base)
d = am - bm
cls = "negligible" if abs(d) <= max(sa, sb) else ("gain" if d < 0 else "loss")
print(f"class {'+'.join(arm)} against {'+'.join(base)}: {am:.2f} s against {bm:.2f} (spreads {sa:.2f}, {sb:.2f}), "
      f"diff {d:+.2f} s ({d / bm * 100:+.1f} %), {cls}")
PY
echo "tables in $T"
