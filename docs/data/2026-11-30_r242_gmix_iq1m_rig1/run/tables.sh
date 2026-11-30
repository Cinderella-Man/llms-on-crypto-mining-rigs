#!/usr/bin/env bash
# R242's tables from the deep lane's results folders (r242.sh's OUT): C1139's prompt_parts.py and summary.py over this
# run's loads, the verdict against C1139's figures (verdict.py), the replies side by side (replies.py: every load of a
# file, gmix-q2 with the switch on against off, and against C1139's loads), the switch's log line in every server log,
# and the deep lane's own tables (deep_table.py).
# The first lane (OUT): loads pg gg ph gh pu1 gu1 ou1 at depths 0 8192 9216; the second (OUT2): gg2 pg2 gu2 pu2 at
# depths 0 8192 8704. CPU only, standard-library Python 3.
# Env: S (this repository's root), OUT and OUT2 (the two lanes' results), RES (the tables); optional BIN (llama-server
# on the rig), MODELS (the model folder on the rig), WORK and WORK2 (the lanes' run folders on the rig), masked in the
# published server lines. Ends with RES/DONE.
set -uo pipefail
: "${S:?}" "${OUT:?}" "${OUT2:?}" "${RES:?}"
D=$S/docs/data/2026-11-30_r242_gmix_iq1m_rig1/run
C=$S/docs/data/2026-11-26_c1139_gmix_prompt_rig1
KP=$S/docs/data/2026-11-04_kpass_profile/run/kpass_parts.py
N="nice -n 19 python3 -I"
mkdir -p "$RES"
rm -f "$RES/DONE"
z() { [ -e "$1.gz" ] && echo "$1.gz" || echo "$1"; }
# --gap-ms 3500 as in C1139: requests are at least 4 s apart (PAUSE=4)
$N "$C/run/prompt_parts.py" --kpass-parts "$KP" --min-ms 10 --gap-ms 3500 \
  --group "pmix=$(z "$OUT/gp-pg.csv"),$OUT/requests-pg.csv" --group "gmix=$(z "$OUT/gp-gg.csv"),$OUT/requests-gg.csv" \
  --host "pmix=$(z "$OUT/hp-ph.csv"),$OUT/requests-ph.csv" --host "gmix=$(z "$OUT/hp-gh.csv"),$OUT/requests-gh.csv" \
  --plain "pmix=$OUT/requests-pu1.csv" --plain "gmix=$OUT/requests-gu1.csv" \
  --base pmix --other gmix --tsv "$RES/prompt_parts.tsv" > "$RES/prompt_parts.md" || exit 1
$N "$C/run/prompt_parts.py" --kpass-parts "$KP" --min-ms 10 --gap-ms 3500 \
  --group "pmix=$(z "$OUT2/gp-pg.csv"),$OUT2/requests-pg2.csv" --group "gmix=$(z "$OUT2/gp-gg.csv"),$OUT2/requests-gg2.csv" \
  --plain "pmix=$OUT2/requests-pu2.csv" --plain "gmix=$OUT2/requests-gu2.csv" \
  --base pmix --other gmix --tsv "$RES/prompt_parts2.tsv" > "$RES/prompt_parts2.md" || exit 1
$N "$C/run/summary.py" --base pmix --other gmix 1="$RES/prompt_parts.tsv" 2="$RES/prompt_parts2.tsv" > "$RES/summary.md"
$N "$D/verdict.py" --now 1="$RES/prompt_parts.tsv" --now 2="$RES/prompt_parts2.tsv" \
  --before 1="$C/prompt_parts.tsv" --before 2="$C/prompt_parts2.tsv" --off 1="$OUT/requests-ou1.csv" \
  --tsv "$RES/verdict.tsv" > "$RES/verdict.md" || exit 1
$N "$D/replies.py" pg="$OUT/requests-pg.csv" ph="$OUT/requests-ph.csv" pu1="$OUT/requests-pu1.csv" \
  c1139_pu1="$C/requests1.csv@pu1" > "$RES/replies_pmix.md"
$N "$D/replies.py" gg="$OUT/requests-gg.csv" gh="$OUT/requests-gh.csv" gu1="$OUT/requests-gu1.csv" \
  > "$RES/replies_gmix.md"
$N "$D/replies.py" gu1_on="$OUT/requests-gu1.csv" ou1_off="$OUT/requests-ou1.csv" c1139_gu1_off="$C/requests1.csv@gu1" \
  > "$RES/replies_gmix_on_off.md"
$N "$D/replies.py" pg2="$OUT2/requests-pg2.csv" pu2="$OUT2/requests-pu2.csv" c1139_pu2="$C/requests2.csv@pu2" \
  > "$RES/replies_pmix2.md"
$N "$D/replies.py" gg2="$OUT2/requests-gg2.csv" gu2="$OUT2/requests-gu2.csv" c1139_gu2_off="$C/requests2.csv@gu2" \
  > "$RES/replies_gmix2.md"
# the switches each server read (its "switches: N set:" line; ggml's own info line for the switch is not in these logs)
{ echo "| lane | load | switches set | GGML_CUDA_MMQ_IQ1_M | GGML_CUDA_MTOK_IQ_FAST | model file |"; echo "|---|---|---:|---|---|---|"
  for o in "1:$OUT" "2:$OUT2"; do
    for f in "${o#*:}"/server-*.log; do
      sw=$(grep -m1 -o "switches: [0-9]* set: .*" "$f")
      n=$(sed 's/switches: \([0-9]*\) set:.*/\1/' <<< "$sw")
      a=$(grep -o "GGML_CUDA_MMQ_IQ1_M=[^ ]*" <<< "$sw"); b=$(grep -o "GGML_CUDA_MTOK_IQ_FAST=[^ ]*" <<< "$sw")
      m=$(grep -m1 -o "load_model: loading model .[^ ]*" "$f" | sed "s#.*/##; s#.\$##")
      echo "| ${o%%:*} | $(basename "$f" .log | sed 's/^server-//') | ${n:--} | ${a:-unset} | ${b:-unset} | ${m:--} |"
    done
  done; } > "$RES/switch_log.md"
$N "$D/diverge.py" gu1_on="$OUT/gu1.jsonl" ou1_off="$OUT/ou1.jsonl" > "$RES/diverge_on_off.md"
$N "$D/diverge.py" pu1="$OUT/pu1.jsonl" gu1_on="$OUT/gu1.jsonl" > "$RES/diverge_pmix_gmix.md"
# every request of each lane, each load's server line and the deep lane's tables; the rig's paths masked when BIN,
# MODELS, WORK and WORK2 are given
mask() {  # mask <lane> <file>: the file with the rig's paths as <BIN>, <MODELS>, <OUT>, in place
  local w=${WORK:-}; [ "$1" = 2 ] && w=${WORK2:-}
  sed -i ${BIN:+-e "s#$BIN#<BIN>#g"} ${MODELS:+-e "s#$MODELS#<MODELS>#g"} ${w:+-e "s#$w/out#<OUT>#g"} "$2"
}
cp "$OUT/requests.csv" "$RES/requests1.csv"; cp "$OUT2/requests.csv" "$RES/requests2.csv"
cp "$OUT/loads.tsv" "$RES/loads1.tsv"; cp "$OUT2/loads.tsv" "$RES/loads2.tsv"
$N "$S/bench/deep_lane/deep_table.py" "$OUT" --control pu --out "$RES/table.md" --tsv "$RES/lane_classes.tsv" > /dev/null
$N "$S/bench/deep_lane/deep_table.py" "$OUT2" --control pu --out "$RES/table2.md" --tsv "$RES/lane_classes2.tsv" > /dev/null
for f in loads1.tsv table.md lane_classes.tsv; do mask 1 "$RES/$f"; done
for f in loads2.tsv table2.md lane_classes2.tsv; do mask 2 "$RES/$f"; done
touch "$RES/DONE"
