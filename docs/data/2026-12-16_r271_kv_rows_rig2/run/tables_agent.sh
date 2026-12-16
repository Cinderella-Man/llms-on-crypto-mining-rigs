#!/usr/bin/env bash
# R271 (Q2012): the agent check's tables, from the repository's root, standard library only (R267's tables.sh,
# docs/data/2026-12-15_r267_rs_replay_agent/run/tables.sh, with this run's arms):
#   bash docs/data/2026-12-16_r271_kv_rows_rig2/run/tables_agent.sh OUT TABLES
# OUT is the check's collected agent/ folder (preset_agent.sh's report step: res/turns.csv, res/attempts.csv, rig/ with
# the server logs and the card log, proxy.jsonl); TABLES a folder for the tables. RUNS: the runs in the order they ran
# (default "pre rows kp0 kp02 rows2 pre2"): pre* the v5 preset, rows* LLAMA_KV_ROWS=1 with the three k-pool device
# switches at 0, kp0* the three switches at 0 alone. The work held fixed for "a task at equal work" is pre's
# (agent_tables.py's REF). Classed: rows against pre (and against kp0 when kp0 ran), kp0 against pre.
# Not run on 2026-12-16 (see launch_agent.sh).
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
RUNS=${RUNS:-pre rows kp0 kp02 rows2 pre2}
R267=docs/data/2026-12-15_r267_rs_replay_agent/run
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
runs_of() { local r out=; for r in $RUNS; do [[ $r == "$1"* ]] && out="${out:+$out,}$r"; done; echo "$out"; }
PRE=$(runs_of pre); ROWS=$(runs_of rows); KP0=$(runs_of kp0)
py bench/agent_check/agent_tables.py "$OUT" pre $RUNS > "$T/agent_tables.console" 2>&1
cp "$OUT/agent.tsv" "$T/agent.tsv"
if [ -n "$KP0" ]; then
  py bench/agent_check/class_arms.py "$OUT/agent.tsv" rows=$ROWS pre=$PRE kp0=$KP0 > "$T/classes_rows.tsv"
  py bench/agent_check/class_arms.py "$OUT/agent.tsv" kp0=$KP0 pre=$PRE > "$T/classes_kp0.tsv"
else
  py bench/agent_check/class_arms.py "$OUT/agent.tsv" rows=$ROWS pre=$PRE > "$T/classes_rows.tsv"
fi
# prompt tokens each run read per task (first attempts), to show where the runs' work differs
py - "$OUT/res/turns.csv" $RUNS > "$T/prompt_by_task.tsv" <<'PY'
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
# ms a decode step by the request's middle context (R267's buckets: 0-3,999, 4,000-7,999, 8,000-15,999, 16,000 up)
args=()
for r in $RUNS; do args+=("$r=$OUT/rig/server-$r.log=$OUT/res/turns.csv"); done
py $R267/steps_replay.py "$T/steps_rows_pre.md" "$T/classes_steps_rows_pre.tsv" rows=$ROWS pre=$PRE "${args[@]}"
if [ -n "$KP0" ]; then
  py $R267/steps_replay.py "$T/steps_kp0_pre.md" "$T/classes_steps_kp0_pre.tsv" kp0=$KP0 pre=$PRE "${args[@]}"
  py $R267/steps_replay.py "$T/steps_rows_kp0.md" "$T/classes_steps_rows_kp0.tsv" rows=$ROWS kp0=$KP0 "${args[@]}"
fi
# each card's memory after the load and at its peak, per run (CONSOLES: the folder of the runs' consoles,
# agent-RUN.console, preset_agent.sh's OUT, the parent of the collected agent/ folder), and each pair's difference
CONSOLES=${CONSOLES:-$OUT/..}
cargs=()
for r in $RUNS; do cargs+=("$r=$CONSOLES/agent-$r.console"); done
py $R267/mem_cards.py "$OUT/rig/cards.csv" "${cargs[@]}" > "$T/mem_cards.tsv"
mem_diff() {
py - "$T/mem_cards.tsv" "$1" "$2" <<'PY'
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
}
mem_diff "$ROWS" "$PRE" > "$T/mem_cards_diff_rows_pre.tsv"
[ -n "$KP0" ] && mem_diff "$KP0" "$PRE" > "$T/mem_cards_diff_kp0_pre.tsv"
[ -n "$KP0" ] && mem_diff "$ROWS" "$KP0" > "$T/mem_cards_diff_rows_kp0.tsv"
# the tasks that ran to a cap (the 12-minute cap or the turn cap) in any run
py - "$OUT/res/attempts.csv" > "$T/capped.tsv" <<'PY'
import csv, sys
print("run\ttask\tcap\twall_s\tturns\tpassed")
for a in csv.DictReader(open(sys.argv[1])):
    if a.get("runaway_kind") in ("time", "turns"):
        print(f"{a['file']}\t{a['task_id']}\t{a['runaway_kind']}\t{a['wall_s']}\t{a['turns']}\t{a['pass']}")
PY
# the same prompts: turns that read the same new tokens on the same cached prefix length in every run (a task's first
# turn, and later turns while the replies were alike), per run their count, new tokens and prompt seconds, and the
# rows arm's class against the preset on those seconds by the release check's rule (better lower)
py - "$OUT/res/turns.csv" "$ROWS" "$PRE" "$KP0" > "$T/same_prompts.tsv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["attempt"] == "1" and r.get("prompt_ms")]
groups = {"rows": sys.argv[2].split(","), "pre": sys.argv[3].split(",")}
if sys.argv[4]:
    groups["kp0"] = sys.argv[4].split(",")
runs = [r for g in groups.values() for r in g]
key = lambda r: (r["task_id"], r["turn"], r["prompt_n"], r["cache_n"])
by = {run: {} for run in runs}
for r in rows:
    if r["arm"] in by:
        by[r["arm"]].setdefault(key(r), []).append(float(r["prompt_ms"]))
common = set.intersection(*(set(k for k, v in by[run].items() if len(v) == 1) for run in runs))
first = sum(1 for k in common if k[1] == "1")
print("run\tturns\tfirst_turns\tnew_tokens\tprompt_s\tms_a_token")
s = {}
tok = sum(int(k[2]) for k in common)
for run in runs:
    s[run] = sum(by[run][k][0] for k in common) / 1000
    print(f"{run}\t{len(common)}\t{first}\t{tok}\t{s[run]:.2f}\t{s[run] * 1000 / tok if tok else 0:.3f}")
def cls(arm, base):
    a, b = groups[arm], groups[base]
    am, bm = sum(s[r] for r in a) / len(a), sum(s[r] for r in b) / len(b)
    sa, sb = max(s[r] for r in a) - min(s[r] for r in a), max(s[r] for r in b) - min(s[r] for r in b)
    d = am - bm
    c = "negligible" if abs(d) <= max(sa, sb) else ("gain" if d < 0 else "loss")
    print(f"class {arm} against {base}: {am:.2f} s against {bm:.2f} (spreads {sa:.2f}, {sb:.2f}), "
          f"diff {d:+.2f} s ({d / bm * 100 if bm else 0:+.1f} %), {c}")
cls("rows", "pre")
if "kp0" in groups:
    cls("kp0", "pre")
    cls("rows", "kp0")
PY
echo "tables in $T"
