#!/usr/bin/env bash
# R275 (Q2016): the tables of r275_load.sh's reply loads and of r275_lane.sh's profiled lane, from the repository's
# root, standard library only (R273's load_tables.sh and R266's lane_tables.sh with this run's arms):
#   WORK=<the run folder on the rig> bash docs/data/2026-12-16_r275_gdn_prologue_rig2/run/tables.sh load OUT TABLES
#   WORK=<the run folder on the rig> bash docs/data/2026-12-16_r275_gdn_prologue_rig2/run/tables.sh lane OUT TABLES
#   WORK=<the run folder on the rig> REF=<LANE=a's OUT> bash docs/data/2026-12-16_r275_gdn_prologue_rig2/run/tables.sh laneb OUT TABLES
# OUT is the collected run folder (STEP=collect), TABLES a folder for the tables. WORK, when given, is written as
# "$WORK" in the copied tables. laneb (r275_lane.sh LANE=b) compares its traces with LANE=a's (REF), from the same boot.
set -u
MODE=${1:?load|lane}; A=${2:?OUT}; T=${3:?TABLES}
D=docs/data/2026-12-16_r275_gdn_prologue_rig2
STEPS=docs/data/2026-12-16_r271_kv_rows_rig2/run/lane_steps.py
MEM=docs/data/2026-12-16_r269_b13338_rig1/run/lane_mem.py
GDN=docs/data/2026-12-15_r266_gdn_floor_rig2/run/gdn_profile.py
py() { nice -n 19 python3 -I "$@"; }
mkdir -p "$T"
# the deep lane's own files, the binary's folder written as <BIN>
for f in table.md classes.tsv requests.csv loads.tsv; do
  [ -f "$A/$f" ] || continue
  sed -E "s#[^ \t]*/llama-server#<BIN>/llama-server#g${WORK:+; s#$WORK#\$WORK#g}" "$A/$f" > "$T/lane_$f"
done
case $MODE in
  load) PAIRS="pro:ref,pro0:ref,rp:ref,rpro:ref,rpro:rp"; MEMPAIRS="pro:ref pro0:ref rp:ref rpro:ref rpro:rp" ;;
  lane) PAIRS="gpro:gref,gpro0:gref,grp:gref,grpro:gref,grpro:grp,dpro:dref,dnf:dref,dnfpro:dref,dnfpro:dnf"
        MEMPAIRS="gpro:gref gpro0:gref grp:gref grpro:gref grpro:grp dpro:dref dnf:dref dnfpro:dnf" ;;
  laneb) PAIRS="grpro0:grp2"; MEMPAIRS="grpro0:grp2" ;;
  *) echo "usage: tables.sh load|lane|laneb OUT TABLES"; exit 1 ;;
esac
# the step, tokens a step, drafted and accepted counts and the md5 of the greedy token ids per load; in the lane the
# arms are named by load (gref1, gref2 are the arm gref's two loads once the arm names are joined below)
if [ "$MODE" != load ]; then
  # one arm name for gref1 and gref2 (and dref1), so that gref has two loads and a spread
  cp "$A/loads.tsv" "$A/loads.tsv.orig"
  awk -F'\t' 'BEGIN { OFS = "\t" } NR > 1 { sub(/^gref[0-9]+$/, "gref", $2); sub(/^dref[0-9]+$/, "dref", $2) } { print }' \
    "$A/loads.tsv.orig" | awk -F'\t' 'BEGIN { OFS = "\t" } NR > 1 { sub(/^grpro0[0-9]*$/, "grpro0", $2) } { print }' > "$A/loads.tsv"
fi
py $STEPS "$A" --pairs "$PAIRS" > "$T/steps.md"
mv "$A/steps.tsv" "$T/steps.tsv"
# each card's MiB after the load (nvidia-smi once the server is up) and at the load's peak (the card log)
for p in $MEMPAIRS; do
  arm=${p%%:*}; ctl=${p##*:}
  py $MEM "$A" --out-dir "$T" --control "$ctl" --arm "$arm" > /dev/null
  mv "$T/mem_diff.tsv" "$T/mem_diff_${arm}_$ctl.tsv"
done
[ "$MODE" != load ] && mv "$A/loads.tsv.orig" "$A/loads.tsv"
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
# per load, the lines that decide the delta-net's path: the switches as the server read them, each context's
# n_rs_seq (the snapshots the delta-net keeps: n_rs_seq + 1) and rs_replay, and the fused-op probe's warnings
for l in "$A"/server-*.log; do
  n=$(basename "$l" .log); n=${n#server-}
  echo "== $n: $(grep -m 1 'switches: [0-9]* set' "$l" | grep -oE '(GGML_CUDA_GDN_[A-Z_]+|LLAMA_RS_REPLAY|LLAMA_GDN_FUSE)=[0-9]+' | tr '\n' ' ')"
  grep -E 'n_rs_seq +=|rs_replay +=|resolve_fused_ops' "$l" | sed -E 's/^[0-9.]+ +[A-Z] +//' | sort | uniq -c
done > "$T/decision_lines.txt"
# the profiled lane: the target's launch groups a step (gdn_profile.py; EVENT_US 7.6 the profiler's own cost a group)
if [ "$MODE" = lane ]; then
  g() { [ -f "$A/gp-$1.csv" ] && echo "$1=$A/gp-$1.csv"; }
  py $GDN "$T" verify4 $(g gref1) $(g gpro) $(g gpro0) $(g grp) $(g grpro) $(g gref2) > "$T/gdn_verify4.console"
  py $GDN "$T" replay $(g grp) $(g grpro) > "$T/gdn_replay.console"
  py $GDN "$T" one $(g dref1) $(g dpro) $(g dnf) $(g dnfpro) > "$T/gdn_one.console"
  py $GDN "$T" onenf $(g dnf) $(g dnfpro) > "$T/gdn_onenf.console"
  # the signatures whose groups a step change against the set's first trace, and the delta-net's own
  for s in verify4 replay one onenf; do
    py $D/run/changed_sigs.py "$T/sigs_$s.tsv" > "$T/changed_sigs_$s.tsv"
  done
fi
# LANE=b against LANE=a's traces (REF): upstream's own path (the replay, the gates block off, the prologue) at four
# tokens against the replay with the fork's gates block and the preset, and at one token against the preset
if [ "$MODE" = laneb ]; then
  R=${REF:?REF=<the collected OUT of LANE=a>}
  g() { [ -f "$A/gp-$1.csv" ] && echo "$1=$A/gp-$1.csv"; }
  r() { [ -f "$R/gp-$1.csv" ] && echo "$1=$R/gp-$1.csv"; }
  py $GDN "$T" prologue4 $(r gref1) $(r gref2) $(r grp) $(g grp2) $(g grpro0) $(g grpro02) > "$T/gdn_prologue4.console"
  py $GDN "$T" replay4 $(r grp) $(g grp2) $(g grpro0) $(g grpro02) > "$T/gdn_replay4.console"
  py $GDN "$T" prologue1 $(r dref1) $(r dnf) $(g dnfpro0) > "$T/gdn_prologue1.console"
  for s in prologue4 replay4 prologue1; do
    py $D/run/changed_sigs.py "$T/sigs_$s.tsv" > "$T/changed_sigs_$s.tsv"
  done
fi
echo "tables in $T"
