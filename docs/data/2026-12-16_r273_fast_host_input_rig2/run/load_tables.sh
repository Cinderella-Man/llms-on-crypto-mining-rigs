#!/usr/bin/env bash
# R273 (Q2014): the tables of r273_load.sh's two loads and of r273_lane.sh's lane, from the repository's root, standard
# library only (R272's load_tables.sh with this run's arms and log lines):
#   bash docs/data/2026-12-16_r273_fast_host_input_rig2/run/load_tables.sh OUT TABLES
# OUT is the collected run folder (STEP=collect), TABLES a folder for the tables (load/ or lane/). WORK, when given, is
# written as "$WORK" in the copied tables (the run folder on the rig). BASE is the arm fast is compared with: pre for
# the two loads (the default), ref for the lane.
set -u
A=${1:?OUT}; T=${2:?TABLES}
BASE=${BASE:-pre}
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
py $STEPS "$A" --pairs fast:$BASE > "$T/steps.md"
mv "$A/steps.tsv" "$T/steps.tsv"
# each card's MiB after the load (nvidia-smi once the server is up) and at the load's peak (the card log)
py $MEM "$A" --out-dir "$T" --control $BASE --arm fast > /dev/null
mv "$T/mem_diff.tsv" "$T/mem_diff_fast_$BASE.tsv"
# per load: the switch as the server read it ("switches: N set", if it lists it), then, in the log's order, every
# context's pipeline parallelism and scheduler copies and the draft's per-size schedulers with their input copies (the
# switch acts only where a scheduler has one input copy). A line belongs to the target context before the draft model
# loads, to the draft context until the server's slot is made, and to the target again after it (its reservation for
# the slot). process_ubatch_graph lines are the MTP draft's at run time: only the draft has per-size schedulers
# (LLAMA_MTP_GRAPH_KEEP=1; the target logs that it has none), and only the draft reads LLAMA_SCHED_PER_SIZE_RESERVE
for l in "$A"/server-*.log; do
  n=$(basename "$l" .log); n=${n#server-}
  echo "== $n: $(grep -m 1 'switches: [0-9]* set' "$l" | grep -oE 'GGML_SCHED_FAST_HOST_INPUT=[0-9]+' || echo 'GGML_SCHED_FAST_HOST_INPUT not in the switches line')"
  awk '/loading draft model/ { ctx = "draft"; next } /new slot, n_ctx/ { ctx = "target, after the slot"; next }
       /^===|common_params_print_info/ { next }
       /pipeline parallelism|sched copies|input copies|per-size scheduler|LLAMA_MTP_GRAPH_KEEP|LLAMA_SCHED_PER_SIZE/ {
         c = (ctx == "" ? "target" : ctx); if ($0 ~ /process_ubatch_graph/) c = "draft, at run time"
         line = $0; sub(/^[0-9.]+ +[A-Z] +/, "", line); printf "%-24s %s\n", c, line }' "$l"
done > "$T/scheduler_lines.txt"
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
