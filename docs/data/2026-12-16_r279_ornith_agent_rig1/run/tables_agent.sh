#!/usr/bin/env bash
# R279 (Q2003): Ornith's agent check's tables, from the repository's root, standard library only:
#   bash docs/data/2026-12-16_r279_ornith_agent_rig1/run/tables_agent.sh OUT TABLES
# R269's tables_agent.sh (docs/data/2026-12-16_r269_b13338_rig1/run/tables_agent.sh) with this run's names, Ornith's
# decode step (run/decode_steps.py: no draft, so a step is one token, C854's context buckets) in place of R267's
# draft-based steps_replay.py, and two more tables: prompt reading by request size (R269's prompt_buckets.py) and the
# host's memory per run (run/host_mem.py). OUT is the check's collected agent/ folder (the release check's report and
# collect steps: res/turns.csv, res/attempts.csv, rig/ with the server logs, the card log and meminfo.log, proxy.jsonl);
# TABLES a folder for the tables. The runs in the order they ran: ref (the base pascal-p106-v5 357ead6d8), new (the
# b13338 candidate 9db04e32e), ref2, new2, the same preset line on each. The work held fixed for "a task at equal work"
# is ref's (agent_tables.py's REF, as in the earlier agent checks). Classed: the candidate (new, new2) against the base
# (ref, ref2), so a gain here is a gain of the candidate.
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
R267=docs/data/2026-12-15_r267_rs_replay_agent
R269=docs/data/2026-12-16_r269_b13338_rig1
D=docs/data/2026-12-16_r279_ornith_agent_rig1
X=new
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
py bench/agent_check/agent_tables.py "$OUT" ref ref ${X} ref2 ${X}2 > "$T/agent_tables.console" 2>&1
cp "$OUT/agent.tsv" "$T/agent.tsv"
py bench/agent_check/class_arms.py "$OUT/agent.tsv" ${X}=${X},${X}2 ref=ref,ref2 > "$T/classes.tsv"
# diagnostic, the same class: the candidate's work (new's) held fixed instead of ref's
OUT_TAG=_ref_${X} py bench/agent_check/agent_tables.py "$OUT" ${X} ref ${X} ref2 ${X}2 > "$T/agent_tables_ref_${X}.console" 2>&1
cp "$OUT/agent_ref_${X}.tsv" "$T/agent_ref_${X}.tsv"
py bench/agent_check/class_arms.py "$T/agent_ref_${X}.tsv" ${X}=${X},${X}2 ref=ref,ref2 > "$T/classes_ref_${X}.tsv"
# diagnostic, the same class, when SKIP_TASKS names tasks (comma-separated) to leave out of every run: a task whose own
# path moves a measure in one run
if [ -n "${SKIP_TASKS:-}" ]; then
  SKIP_TASKS=$SKIP_TASKS OUT_TAG=_skip py bench/agent_check/agent_tables.py "$OUT" ref ref ${X} ref2 ${X}2 > "$T/agent_tables_skip.console" 2>&1
  cp "$OUT/agent_skip.tsv" "$T/agent_skip.tsv"
  py bench/agent_check/class_arms.py "$T/agent_skip.tsv" ${X}=${X},${X}2 ref=ref,ref2 > "$T/classes_skip.tsv"
fi
# prompt tokens each run read per task (first attempts), to show where the runs' work differs
py - "$OUT/res/turns.csv" ref ${X} ref2 ${X}2 > "$T/prompt_by_task.tsv" <<'PY'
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
# ms a decode step by the request's middle context, per run, and its class (Ornith: one token a step)
py $D/run/decode_steps.py "$OUT/res/turns.csv" ${X},${X}2 ref,ref2 > "$T/decode_steps.md"
# prompt reading by the size of each request's new tokens, per run, and its class per size
py $R269/run/prompt_buckets.py "$OUT/res/turns.csv" ${X},${X}2 ref,ref2 > "$T/prompt_buckets.tsv"
# graph reallocations per run
rargs=()
for r in ref ${X} ref2 ${X}2; do rargs+=("$r=$OUT/rig/server-$r.log"); done
py scripts/realloc_counts.py "${rargs[@]}" > "$T/reallocs.tsv"
# each card's memory after the load and at its peak, per run, and the candidate's difference per card (CONSOLES is the
# folder of the runs' consoles, agent-RUN.console: preset_agent.sh's OUT, the parent of the collected agent/ folder)
CONSOLES=${CONSOLES:-$OUT/..}
cargs=()
for r in ref ${X} ref2 ${X}2; do cargs+=("$r=$CONSOLES/agent-$r.console"); done
CARDS=$OUT/rig/cards.csv
[ -f "$CARDS" ] || { [ -f "$CARDS.gz" ] && zcat "$CARDS.gz" > "$T/.cards.csv" && CARDS=$T/.cards.csv; }
py $R267/run/mem_cards.py "$CARDS" "${cargs[@]}" > "$T/mem_cards.tsv"
# each card's busy SM clock per run, over the run's tasks (C854's busy_clocks.py; DAY the runs' date on the rig)
DAY=${DAY:-2026-12-16}
bargs=()
for r in ref ${X} ref2 ${X}2; do
  from=$(sed -nE "s/^([0-9:]{8}) client reaches $r through the relay.*/\1/p" "$CONSOLES/agent-$r.console" | tail -n 1)
  to=$(sed -nE "s/^([0-9:]{8}) client arm $r done.*/\1/p" "$CONSOLES/agent-$r.console" | tail -n 1)
  bargs+=("$r=$CARDS" "$DAY $from" "$DAY $to")
done
py docs/data/2026-11-18_c854b_p106_check/run/busy_clocks.py "${bargs[@]}" > "$T/clocks.tsv"
rm -f "$T/.cards.csv"
# the rig host's memory per run: at the start, after the load, the lowest MemAvailable and the highest swap
py $D/run/host_mem.py "$OUT/rig/meminfo.log" "${cargs[@]}" > "$T/host_mem.tsv"
py - "$T/mem_cards.tsv" ${X},${X}2 ref,ref2 > "$T/mem_cards_diff.tsv" <<'PY'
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
# run their count, new tokens and prompt seconds, and the candidate's class against the base on those seconds by the
# release check's rule (better lower).
py - "$OUT/res/turns.csv" ${X},${X}2 ref,ref2 > "$T/same_prompts.tsv" <<'PY'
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
