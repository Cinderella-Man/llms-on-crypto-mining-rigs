#!/usr/bin/env bash
# R268's tables from the deep lane's results folder (r268.sh's OUT), R121's reading
# (docs/data/2026-11-17_r121_flash_step_map/run/tables.sh) without its first-request parts: every profiler file cut
# into one file per generation request (R121's split_trace.py), then per request S37's step split of the host profiles
# (2026-11-10_served_step_split/run/step_split.py), R49's verify pass by part of the group profiles
# (2026-11-10_served_verify_parts/run/verify_parts.py, R41's parts) and every main pass's kernels by kind
# (pass_table.py), then compare.py. CPU only, standard-library Python 3; one request in memory at a time.
# Env: S (this repository's root), OUT (the deep lane's results: requests.csv, st-*.jsonl, hp-*.csv, gp-*.csv), RES
# (the tables). Ends with RES/DONE.
set -uo pipefail
: "${S:?}" "${OUT:?}" "${RES:?}"
D=$S/docs/data/2026-12-15_r268_replay_profile_rig2/run
SPT=$S/docs/data/2026-11-17_r121_flash_step_map/run/split_trace.py
SPL=$S/docs/data/2026-11-10_served_step_split/run/step_split.py
VP=$S/docs/data/2026-11-10_served_verify_parts/run/verify_parts.py
KP=$S/docs/data/2026-11-04_kpass_profile/run/kpass_parts.py
PS=$S/scripts/prof_summary.py
N="nice -n 19 python3 -I"
NAMES="d0p1 d0p2 d0s d4096p1 d4096p2 d4096s"
CSV_NAMES=$(echo $NAMES | tr ' ' ,)
mkdir -p "$RES/pieces" "$RES/split" "$RES/verify" "$RES/passes"
rm -f "$RES/DONE"
log() { echo "$(date -Is) $*" | tee -a "$RES/status.txt"; }

for f in "$OUT"/hp-*.csv; do
  l=$(basename "$f" .csv); l=${l#hp-}
  log "host profile $l"
  $N "$SPT" "$f" --out "$RES/pieces/$l" --names "$CSV_NAMES" > "$RES/pieces/$l.txt" || log "$l: split_trace.py: not every request found"
  first=1
  for n in $NAMES; do
    [ -f "$RES/pieces/$l/$n.csv" ] || continue
    $N "$SPL" "$RES/pieces/$l/$n.csv" --load "$l" --requests "$n" --tsv "$RES/split/.$l-$n.tsv" > "$RES/split/$l-$n.md"
    if [ $first = 1 ]; then cat "$RES/split/.$l-$n.tsv"; first=0; else tail -n +2 "$RES/split/.$l-$n.tsv"; fi
    rm -f "$RES/split/.$l-$n.tsv"
  done > "$RES/split/$l.tsv"
  mv "$RES/pieces/$l.txt" "$RES/split/$l-pieces.txt"
  rm -rf "$RES/pieces/$l"
done

for f in "$OUT"/gp-*.csv; do
  l=$(basename "$f" .csv); l=${l#gp-}
  log "group profile $l"
  $N "$SPT" "$f" --out "$RES/pieces/$l" --names "$CSV_NAMES" > "$RES/pieces/$l.txt" || log "$l: split_trace.py: not every request found"
  for n in $NAMES; do
    [ -f "$RES/pieces/$l/$n.csv" ] || continue
    mkdir -p "$RES/verify/$l/$n"
    $N "$VP" --kpass-parts "$KP" --prof-summary "$PS" --event-us 7.6 --out "$RES/verify/$l/$n" \
      "$RES/pieces/$l/$n.csv" > "$RES/verify/$l/$n/report.md" 2> "$RES/verify/$l/$n/stderr.txt"
    rm -f "$RES/verify/$l/$n/verify-r1.csv"  # the kept rows: a copy of the piece's
    $N "$D/pass_table.py" --verify-parts "$VP" --event-us 7.6 "$RES/pieces/$l/$n.csv" > "$RES/passes/$l-$n.tsv"
  done
  mv "$RES/pieces/$l.txt" "$RES/verify/$l-pieces.txt"
  rm -rf "$RES/pieces/$l"
done

log "compare"
$N "$D/compare.py" --out "$OUT" --res "$RES" --names "$CSV_NAMES" > "$RES/compare.md"
log "done"
touch "$RES/DONE"
