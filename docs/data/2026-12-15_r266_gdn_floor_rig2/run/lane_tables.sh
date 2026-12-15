#!/usr/bin/env bash
# R266 (Q1996): the deep lane's tables (R264's lane_tables.sh with C308's arms), from the repository's root, standard library only:
#   WORK=<the lane's folder on the rig> bash docs/data/2026-12-15_r266_gdn_floor_rig2/run/lane_tables.sh OUT TABLES
# OUT is the lane's collected output (r266_lane.sh STEP=collect: requests.csv, loads.tsv, table.md, classes.tsv,
# fit_<load>.txt and the group profiles gp-<arm>.csv); TABLES a folder for the tables. WORK, when given, is written
# as "$WORK" in the copied tables (the profiles' paths on the rig). For LANE=rest's output: BASE1 (the first lane's
# gp-p1.csv, for b1) and BASE_PG (the first lane's gp-pg.csv, against this lane's pg).
set -u
OUT=${1:?OUT}; T=${2:?TABLES}
D=docs/data/2026-12-15_r266_gdn_floor_rig2
mkdir -p "$T"
py() { nice -n 19 python3 -I "$@"; }
# the deep lane's own tables (deep_table.py: generation, the step on each pass, prompts, the draft, the checks)
for f in table.md classes.tsv requests.csv loads.tsv; do
  if [ -n "${WORK:-}" ]; then sed "s#$WORK#\$WORK#g" "$OUT/$f" > "$T/lane_$f"; else cp "$OUT/$f" "$T/lane_$f"; fi
done
# the launch groups of the target's pass: 4-token verify passes (pg unset; g1, g2, g4 both switches at 1, 2 and 4
# column groups) and one-token passes (p1 unset, b1 both at CG_BEST); with LANE=rest's traces also there, the update
# alone (fg), the gates block alone (ag), and the replay form (rp unset, rg both); EVENT_US (7.6) is the profiler's own
# cost a group taken off for the estimates
args=(pg="$OUT/gp-pg.csv")
for a in g1 g2 g4 fg ag; do [ -f "$OUT/gp-$a.csv" ] && args+=("$a=$OUT/gp-$a.csv"); done
py $D/run/gdn_profile.py "$T" verify4 "${args[@]}" > "$T/gdn_verify4.console"
# BASE1: the one-token unset trace (default OUT's gp-p1.csv; the rest lane has none and takes the first lane's)
B1=${BASE1:-$OUT/gp-p1.csv}
[ -f "$OUT/gp-b1.csv" ] && [ -f "$B1" ] && py $D/run/gdn_profile.py "$T" one p1="$B1" b1="$OUT/gp-b1.csv" > "$T/gdn_one.console"
[ -f "$OUT/gp-rg.csv" ] && py $D/run/gdn_profile.py "$T" replay rp="$OUT/gp-rp.csv" rg="$OUT/gp-rg.csv" > "$T/gdn_replay.console"
# BASE_PG: another lane's unset 4-token trace (the first lane's gp-pg.csv), against this lane's pg: two unset loads of
# the same build, so their difference is the spread of one load's figures
[ -n "${BASE_PG:-}" ] && [ -f "$BASE_PG" ] && py $D/run/gdn_profile.py "$T" unset pg0="$BASE_PG" pg="$OUT/gp-pg.csv" > "$T/gdn_unset.console"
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
