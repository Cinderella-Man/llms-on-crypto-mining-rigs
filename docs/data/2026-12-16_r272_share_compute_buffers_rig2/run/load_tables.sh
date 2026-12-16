#!/usr/bin/env bash
# R272 (Q2013): the tables of r272_load.sh's two loads, from the repository's root, standard library only:
#   bash docs/data/2026-12-16_r272_share_compute_buffers_rig2/run/load_tables.sh OUT TABLES
# OUT is the collected run folder (STEP=collect), TABLES a folder for the tables (load/). WORK, when given, is written
# as "$WORK" in the copied tables (the run folder on the rig).
set -u
A=${1:?OUT}; T=${2:?TABLES}
STEPS=docs/data/2026-12-16_r271_kv_rows_rig2/run/lane_steps.py
MEM=docs/data/2026-12-16_r269_b13338_rig1/run/lane_mem.py
py() { nice -n 19 python3 -I "$@"; }
mkdir -p "$T"
# the deep lane's own files, the binary's folder written as <BIN>
for f in table.md classes.tsv requests.csv loads.tsv; do
  [ -f "$A/$f" ] || continue
  sed -E "s#[^ \t]*/llama-server#<BIN>/llama-server#g${WORK:+; s#$WORK#\$WORK#g}" "$A/$f" > "$T/lane_$f"
done
# the step, tokens a step, drafted and accepted counts and the md5 of the greedy token ids per load
py $STEPS "$A" --pairs sh:pre > "$T/steps.md"
mv "$A/steps.tsv" "$T/steps.tsv"
# each card's MiB after the load (nvidia-smi once the server is up) and at the load's peak (the card log)
py $MEM "$A" --out-dir "$T" --control pre --arm sh > /dev/null
mv "$T/mem_diff.tsv" "$T/mem_diff_sh_pre.tsv"
# per load: the switch as the server read it ("switches: N set"), then, in the log's order, every context's pipeline
# parallelism, the draft context's sharing decision and each context's compute buffers per card. A line belongs to the
# target context before the draft model loads, to the draft context until the server's slot is made, and to the
# target again after it (its reservation for the slot)
for l in "$A"/server-*.log; do
  n=$(basename "$l" .log); n=${n#server-}
  echo "== $n: $(grep -m 1 'switches: [0-9]* set' "$l" | grep -oE 'LLAMA_SHARE_COMPUTE_BUFFERS=[0-9]+' || echo 'LLAMA_SHARE_COMPUTE_BUFFERS unset')"
  awk '/loading draft model/ { ctx = "draft"; next } /new slot, n_ctx/ { ctx = "target, after the slot"; next }
       /pipeline parallelism|sched_shared_parent|compute buffer size|retrying without pipeline|LLAMA_PP_MULTI_SPLIT/ {
         line = $0; sub(/^[0-9.]+ +[A-Z] +/, "", line); printf "%-24s %s\n", (ctx == "" ? "target" : ctx), line }' "$l"
done > "$T/decision_lines.txt"
# the host per load (the RAM watchdog's samples, every 0.5 s): the lowest MemAvailable and the most swap in use
py - "$A" > "$T/host_mem.tsv" <<'PY'
import glob, os, sys
print("load\tsamples\tmin_mem_available_mib\tmax_swap_used_mib\tkill")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "ram_watchdog-*.tsv")), key=os.path.getmtime):
    av, sw, kill = [], [], ""
    for line in open(f):
        if line.startswith("#"):
            if "KILL" in line:
                kill = line.split("KILL", 1)[1].strip()
            continue
        c = line.rstrip("\n").split("\t")
        if len(c) < 6 or not c[1].isdigit():
            continue
        av.append(int(c[1]))
        sw.append(int(c[4] or 0))
    print(f"{os.path.basename(f)[len('ram_watchdog-'):-4]}\t{len(av)}\t{min(av) if av else ''}\t{max(sw) if sw else ''}\t{kill}")
PY
echo "tables in $T"
