#!/usr/bin/env bash
# R270 (Q2006): the deep lane's tables, from the repository's root, standard library only:
#   WORK=<the lane's folder on the rig> bash docs/data/2026-12-15_r270_hc8_profile_rig1/run/lane_tables.sh OUT TABLES
# OUT is the lane's collected output (r270_lane.sh STEP=collect: requests.csv, loads.tsv, table.md, classes.tsv,
# fit_<load>.txt and the group profiles gp-<arm>.csv); TABLES a folder for the tables. WORK, when given, is written
# as "$WORK" in the copied tables (the profiles' paths on the rig).
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
D=docs/data/2026-12-15_r270_hc8_profile_rig1
H=docs/data/2026-12-15_r264_hc_fused_rig1/run/hc_profile.py  # R264's: launch groups keyed by ops and weight names
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
# the deep lane's own tables (deep_table.py: generation, the step on each pass, prompts, the draft, the checks)
for f in table.md classes.tsv requests.csv loads.tsv; do
  if [ -n "${WORK:-}" ]; then sed "s#$WORK#\$WORK#g" "$OUT/$f" > "$T/lane_$f"; else cp "$OUT/$f" "$T/lane_$f"; fi
done
# the launch groups of the target's pass, the maker's file first: 4-token verify passes (pg maker's, hg 8-bit) and
# one-token passes (p1, h1). A signature does not hold the weights' types, so each hyper-connection product and the
# router line up across the two files.
py $H "$T" verify4 pg="$OUT/gp-pg.csv" hg="$OUT/gp-hg.csv" > "$T/hc_verify4.console"
py $H "$T" one p1="$OUT/gp-p1.csv" h1="$OUT/gp-h1.csv" > "$T/hc_one.console"
# per weight class: groups, us a step and us a call in each file, the difference, and the same less the profiler's
# own cost a group (EVENT_US, 7.6)
py $D/run/hc8_parts.py "$T/sigs_verify4.tsv" pg hg > "$T/parts_verify4.tsv"
py $D/run/hc8_parts.py "$T/sigs_one.tsv" p1 h1 > "$T/parts_one.tsv"
# each card's used MiB after each load (the lane's fit_<load>.txt), and the host's MemAvailable
py - "$OUT" > "$T/lane_fit.tsv" <<'PY'
import glob, os, re, sys
loads = [l.split("\t")[0] for l in open(os.path.join(sys.argv[1], "loads.tsv")).read().splitlines()[1:]]
print("load\t" + "\t".join(f"card{i}_mib" for i in range(9)) + "\tmem_available_mib")
for load in loads:
    p = os.path.join(sys.argv[1], f"fit_{load}.txt")
    if not os.path.exists(p):
        continue
    used, avail = {}, ""
    for line in open(p):
        m = re.match(r"^(\d+), (\d+), (\d+)$", line.strip())
        if m:
            used[int(m.group(1))] = m.group(2)
        m = re.match(r"^MemAvailable:\s+(\d+) kB", line)
        if m:
            avail = str(int(m.group(1)) // 1024)
    print(load + "\t" + "\t".join(used.get(i, "") for i in range(9)) + "\t" + avail)
PY
echo "tables in $T"
