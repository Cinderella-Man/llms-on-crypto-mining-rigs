#!/usr/bin/env bash
# R276 (Q2019): the agent check's tables, from the repository's root, standard library only (R273's tables_agent.sh,
# docs/data/2026-12-16_r273_fast_host_input_rig2/run/tables_agent.sh, with this run's arms):
#   bash docs/data/2026-12-16_r276_short_rows_rig1/run/tables_agent.sh OUT TABLES
# OUT is the check's collected agent/ folder (preset_agent.sh's report step: res/turns.csv, res/attempts.csv, rig/ with
# the server logs and the card log, proxy.jsonl); TABLES a folder for the tables. RUNS: the runs in the order they ran
# (default "ref short ref2 short2"): ref* the v5 preset, short* the preset plus GGML_CUDA_SHORT_ROWS=1. The work
# held fixed for "a task at equal work" is ref's (agent_tables.py's REF). Classed: short against ref.
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
RUNS=${RUNS:-ref short ref2 short2}
R267=docs/data/2026-12-15_r267_rs_replay_agent/run
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
runs_of() { local r out=; for r in $RUNS; do [[ $r == "$1"* ]] && out="${out:+$out,}$r"; done; echo "$out"; }
REF=$(runs_of ref); SHORT=$(runs_of short)
py bench/agent_check/agent_tables.py "$OUT" ref $RUNS > "$T/agent_tables.console" 2>&1
cp "$OUT/agent.tsv" "$T/agent.tsv"
py bench/agent_check/class_arms.py "$OUT/agent.tsv" short=$SHORT ref=$REF > "$T/classes_short.tsv"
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
py $R267/steps_replay.py "$T/steps_short_ref.md" "$T/classes_steps_short_ref.tsv" short=$SHORT ref=$REF "${args[@]}"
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
mem_diff "$SHORT" "$REF" > "$T/mem_cards_diff_short_ref.tsv"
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
# short arm's class against the preset on those seconds by the release check's rule (better lower)
py - "$OUT/res/turns.csv" "$SHORT" "$REF" > "$T/same_prompts.tsv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["attempt"] == "1" and r.get("prompt_ms")]
groups = {"short": sys.argv[2].split(","), "ref": sys.argv[3].split(",")}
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
cls("short", "ref")
PY
echo "tables in $T"
