#!/usr/bin/env bash
# R271 (Q2012): the deep lane's tables, from the repository's root, standard library only:
#   bash docs/data/2026-12-16_r271_kv_rows_rig2/run/lane_tables.sh A_OUT TABLES [K_OUT]
# A_OUT is r271_lane.sh's collected folder of LANE=a (the step, no profiler); TABLES a folder for the tables (lane_a/);
# K_OUT, when given, kpool_on_check.sh's collected folder (kpool_on/abort.txt: the switches the server read, its
# assert and the backtrace's functions).
# WORK_A, when given, is written as "$WORK" in the copied tables (the run folder on the rig). LANE=b (the group
# profile) did not run: the row lists turned themselves off on the P106 (lane a's server logs), so there was no
# row-list attention to profile.
set -u
A=${1:?A_OUT}; T=${2:?TABLES}; K=${3:-}
D=docs/data/2026-12-16_r271_kv_rows_rig2/run
MEM=docs/data/2026-12-16_r269_b13338_rig1/run/lane_mem.py
py() { nice -n 19 python3 -I "$@"; }
copy() {  # copy SRC DST WORK: the deep lane's own files, the rig's run folder written as $WORK, the binary's folder as <BIN>
  for f in table.md classes.tsv requests.csv loads.tsv; do
    [ -f "$1/$f" ] || continue
    sed -E "s#[^ \t]*/llama-server#<BIN>/llama-server#g${3:+; s#$3#\$WORK#g}" "$1/$f" > "$2/lane_$f"
  done
}
# per load (stopped loads too): the row-list and k-pool switches as the server read them (its "switches: N set" line)
# and its warnings from the fused-op probe (resolve_fused_ops)
switch_lines() {
  for l in "$1"/server-*.log "$1"/stopped/*/server-*.log; do
    [ -f "$l" ] || continue
    echo "== ${l#$1/}: $(grep -m 1 'switches: [0-9]* set' "$l" | grep -oE 'LLAMA_(KV_ROWS|QSA_KPOOL_DEV|QSA_KPOOL_STAGE|QSA_POOL_MASK_DEV)=[0-9]+' | tr '\n' ' ')"
    grep -E "resolve_fused_ops" "$l" | sed -E 's/^[0-9.:]+ +//' | sort | uniq -c
  done
}

mkdir -p "$T/lane_a"
copy "$A" "$T/lane_a" "${WORK_A:-}"
py $D/lane_steps.py "$A" > "$T/lane_a/steps.md"
mv "$A/steps.tsv" "$T/lane_a/steps.tsv"
for arm in rows kp0; do
  mkdir -p "$T/lane_a/mem_$arm"
  py $MEM "$A" --out-dir "$T/lane_a/mem_$arm" --control ref --arm "$arm" > /dev/null
done
py $MEM "$A" --out-dir "$T/lane_a" --control kp0 --arm rows > /dev/null
mv "$T/lane_a/mem_diff.tsv" "$T/lane_a/mem_diff_rows_kp0.tsv"
for arm in rows kp0; do mv "$T/lane_a/mem_$arm/mem_diff.tsv" "$T/lane_a/mem_diff_${arm}_ref.tsv"; done
mv "$T/lane_a/mem_rows/mem_cards.tsv" "$T/lane_a/mem_cards.tsv"
rm -rf "$T/lane_a/mem_rows" "$T/lane_a/mem_kp0"
switch_lines "$A" > "$T/lane_a/switch_lines.txt"
# the host per load (the RAM watchdog's samples, every 0.5 s): the lowest MemAvailable, the most swap in use, the
# most swapped out in its 10-second window, and whether the watchdog stopped the server (stopped/<load>-<n>/)
host_mem() {
py - "$1" <<'PY'
import glob, os, sys
out = sys.argv[1]
files = sorted(glob.glob(os.path.join(out, "ram_watchdog-*.tsv")) + glob.glob(os.path.join(out, "stopped", "*", "ram_watchdog-*.tsv")),
               key=os.path.getmtime)
print("load\tstopped\tsamples\tmin_mem_available_mib\tmax_swap_used_mib\tmax_swapout_10s_mib\tkill")
for f in files:
    load = os.path.basename(f)[len("ram_watchdog-"):-4]
    stop = os.path.basename(os.path.dirname(f)) if "/stopped/" in f else ""
    av, sw, so, kill, n = [], [], [], "", 0
    for line in open(f):
        if line.startswith("#"):
            if "KILL" in line:
                kill = line.split("KILL", 1)[1].strip()
            continue
        c = line.rstrip("\n").split("\t")
        if len(c) < 6 or not c[1].isdigit():
            continue
        n += 1
        av.append(int(c[1]))
        sw.append(int(c[4] or 0))
        so.append(int(c[5] or 0))
    print(f"{load}\t{stop}\t{n}\t{min(av) if av else ''}\t{max(sw) if sw else ''}\t{max(so) if so else ''}\t{kill}")
PY
}
host_mem "$A" > "$T/lane_a/host_mem.tsv"
# the requests the stopped loads finished before the watchdog stopped them (stopped/<load>-<n>/requests-<load>.csv):
# the same step, tokens a step and token ids as lane_steps.py
py - "$A" > "$T/lane_a/stopped_requests.tsv" <<'PY'
import csv, glob, os, sys
print("stop\tarm\tdepth\tpass\tstep_ms\ttokens_per_step\tdraft_n\tdraft_accepted\tids_md5")
for f in sorted(glob.glob(os.path.join(sys.argv[1], "stopped", "*", "requests-*.csv")), key=os.path.getmtime):
    for r in csv.DictReader(open(f)):
        if r["kind"] != "decode":
            continue
        n, acc = int(r["gen_n"]), int(r["draft_accepted"] or 0)
        print(f"{os.path.basename(os.path.dirname(f))}\t{r['arm']}\t{r['depth']}\t{r['pass']}\t"
              f"{float(r['gen_ms']) / (n - acc):.2f}\t{n / (n - acc):.3f}\t{r['draft_n']}\t{acc}\t{r['ids_md5']}")
PY

if [ -n "$K" ]; then
  mkdir -p "$T/kpool_on"
  for l in "$K"/server-*.log; do
    echo "== $(basename "$l"): $(grep -m 1 'switches: [0-9]* set' "$l" | grep -oE 'LLAMA_(KV_ROWS|QSA_KPOOL_DEV|QSA_KPOOL_STAGE|QSA_POOL_MASK_DEV)=[0-9]+' | tr '\n' ' ')"
    grep -m 1 'GGML_ASSERT' "$l" | sed -E 's#^[0-9.:]+ +##; s#^.*/src/(models|llama)#src/\1#'
    grep -E '^#[0-9]+ +0x[0-9a-f]+ in ' "$l" | sed -E 's/^(#[0-9]+) +0x[0-9a-f]+ in ([^(]*).*/\1 \2/' | sed 's/ *$//' | grep -v '__libc\|_start$\|wait4'
  done > "$T/kpool_on/abort.txt"
  grep -h 'DEEP_FAILED' "$K/console.txt" | sed -E 's/ [0-9T:+-]+$//' >> "$T/kpool_on/abort.txt"
fi
echo "tables in $T"
