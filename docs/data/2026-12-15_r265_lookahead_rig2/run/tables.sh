#!/usr/bin/env bash
# R265 (Q1109): the agent check's tables, from the repository's root, standard library only:
#   TAG=la bash docs/data/2026-12-15_r265_lookahead_rig2/run/tables.sh OUT TABLES
# A copy of R267's tables.sh (docs/data/2026-12-15_r267_rs_replay_agent/run/tables.sh) with the arm named by TAG, plus
# the lookahead's counters per task and a fit of a guess's cost per request (run/la_agent.py). OUT is the check's
# collected agent/ folder (preset_agent.sh's report step: res/turns.csv, res/attempts.csv, res/<run>/<task>/a1/metrics_*,
# rig/ with the server logs and the card log, proxy.jsonl); TABLES a folder for the tables. The runs in the order they
# ran: pre (the v5 preset), TAG (the same with LLAMA_SPEC_LOOKAHEAD=1 at the floor the run names), pre2, TAG2. The work
# held fixed for "a task at equal work" is pre's (agent_tables.py's REF, as in the earlier agent checks). Classed: the
# lookahead (TAG, TAG2) against the preset (pre, pre2), so a gain here is a gain of the lookahead.
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
D=docs/data/2026-12-15_r265_lookahead_rig2
R267=docs/data/2026-12-15_r267_rs_replay_agent
X=${TAG:-la}
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
py bench/agent_check/agent_tables.py "$OUT" pre pre ${X} pre2 ${X}2 > "$T/agent_tables.console" 2>&1
cp "$OUT/agent.tsv" "$T/agent.tsv"
py bench/agent_check/class_arms.py "$OUT/agent.tsv" ${X}=${X},${X}2 pre=pre,pre2 > "$T/classes.tsv"
# diagnostic, the same class: the lookahead's work (TAG's) held fixed instead of pre's
OUT_TAG=_ref_${X} py bench/agent_check/agent_tables.py "$OUT" ${X} pre ${X} pre2 ${X}2 > "$T/agent_tables_ref_${X}.console" 2>&1
cp "$OUT/agent_ref_${X}.tsv" "$T/agent_ref_${X}.tsv"
py bench/agent_check/class_arms.py "$T/agent_ref_${X}.tsv" ${X}=${X},${X}2 pre=pre,pre2 > "$T/classes_ref_${X}.tsv"
# diagnostic, the same class, when SKIP_TASKS names tasks (comma-separated) to leave out of every run: a task whose own
# path moves a measure in one run
if [ -n "${SKIP_TASKS:-}" ]; then
  SKIP_TASKS=$SKIP_TASKS OUT_TAG=_skip py bench/agent_check/agent_tables.py "$OUT" pre pre ${X} pre2 ${X}2 > "$T/agent_tables_skip.console" 2>&1
  cp "$OUT/agent_skip.tsv" "$T/agent_skip.tsv"
  py bench/agent_check/class_arms.py "$T/agent_skip.tsv" ${X}=${X},${X}2 pre=pre,pre2 > "$T/classes_skip.tsv"
fi
# prompt tokens each run read per task (first attempts), to show where the runs' work differs
py - "$OUT/res/turns.csv" pre ${X} pre2 ${X}2 > "$T/prompt_by_task.tsv" <<'PY'
import collections, csv, sys
runs = sys.argv[2:]
tok, turns = collections.defaultdict(int), collections.defaultdict(int)
for r in csv.DictReader(open(sys.argv[1])):
    if r["attempt"] == "1" and r.get("prompt_n"):
        tok[(r["task_id"], r["arm"])] += int(r["prompt_n"])
        turns[(r["task_id"], r["arm"])] += 1
tasks = sorted({k[0] for k in tok})
print("task\t" + "\t".join(f"{x}_prompt_tokens\t{x}_turns" for x in runs))
for t in tasks:
    print(t + "\t" + "\t".join(f"{tok[(t, x)]}\t{turns[(t, x)]}" for x in runs))
print("all\t" + "\t".join(f"{sum(tok[(t, x)] for t in tasks)}\t{sum(turns[(t, x)] for t in tasks)}" for x in runs))
PY
# ms a decode step by the request's middle context, and its class
args=()
for r in pre ${X} pre2 ${X}2; do args+=("$r=$OUT/rig/server-$r.log=$OUT/res/turns.csv"); done
py $R267/run/steps_replay.py "$T/steps.md" "$T/classes_steps.tsv" ${X}=${X},${X}2 pre=pre,pre2 "${args[@]}"
# each card's memory after the load and at its peak, per run, and the lookahead's difference per card (CONSOLES is the
# folder of the runs' consoles, agent-RUN.console: preset_agent.sh's OUT, the parent of the collected agent/ folder)
CONSOLES=${CONSOLES:-$OUT/..}
cargs=()
for r in pre ${X} pre2 ${X}2; do cargs+=("$r=$CONSOLES/agent-$r.console"); done
py $R267/run/mem_cards.py "$OUT/rig/cards.csv" "${cargs[@]}" > "$T/mem_cards.tsv"
py - "$T/mem_cards.tsv" ${X},${X}2 pre,pre2 > "$T/mem_cards_diff.tsv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1]), delimiter="\t"))
arm, base = sys.argv[2].split(","), sys.argv[3].split(",")
print("card\tmeasure\tarm_runs\tbase_runs\tdiff_mib\tclass")
for card in sorted({r["card"] for r in rows}, key=int):
    for m in ("after_load_mib", "peak_mib"):
        v = lambda runs: [int(r[m]) for run in runs for r in rows if r["run"] == run and r["card"] == card and r[m]]
        a, b = v(arm), v(base)
        if len(a) != len(arm) or len(b) != len(base):
            continue
        d = sum(a) / len(a) - sum(b) / len(b)
        sp = max(max(a) - min(a), max(b) - min(b))
        cls = "negligible" if abs(d) <= sp else ("gain" if d < 0 else "loss")
        print(f"{card}\t{m}\t{' '.join(map(str, a))}\t{' '.join(map(str, b))}\t{d:+.1f}\t{cls}")
PY
# the tasks that ran to a cap (the 12-minute cap or the turn cap) in any run
py - "$OUT/res/attempts.csv" > "$T/capped.tsv" <<'PY'
import csv, sys
print("run\ttask\tcap\twall_s\tturns\tpassed")
for a in csv.DictReader(open(sys.argv[1])):
    if a.get("runaway_kind") in ("time", "turns"):
        print(f"{a['file']}\t{a['task_id']}\t{a['runaway_kind']}\t{a['wall_s']}\t{a['turns']}\t{a['pass']}")
PY
# the same prompts: turns that read the same new tokens on the same cached prefix length in all four runs (a task's
# first turn, and later turns while the replies were alike), matched on (task, turn, new tokens, cached tokens); per
# run their count, new tokens and prompt seconds, and the lookahead's class against the preset on those seconds by the
# release check's rule (better lower). The lookahead changes the decode steps, not how a prompt is read, so these
# should match
py - "$OUT/res/turns.csv" ${X},${X}2 pre,pre2 > "$T/same_prompts.tsv" <<'PY'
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
    print(f"{run}\t{len(common)}\t{first}\t{tok}\t{s[run]:.2f}\t{s[run] * 1000 / tok if tok else 0:.3f}")
am, bm = sum(s[r] for r in arm) / len(arm), sum(s[r] for r in base) / len(base)
sa, sb = max(s[r] for r in arm) - min(s[r] for r in arm), max(s[r] for r in base) - min(s[r] for r in base)
d = am - bm
cls = "negligible" if abs(d) <= max(sa, sb) else ("gain" if d < 0 else "loss")
print(f"class {'+'.join(arm)} against {'+'.join(base)}: {am:.2f} s against {bm:.2f} (spreads {sa:.2f}, {sb:.2f}), "
      f"diff {d:+.2f} s ({d / bm * 100 if bm else 0:+.1f} %), {cls}")
PY
# the lookahead's counters per task (/metrics before and after each task) and per request, and a guess's cost
py $D/run/la_agent.py "$OUT" pre ${X} pre2 ${X}2 --tsv-dir "$T" > "$T/la_agent.md"
echo "tables in $T"
