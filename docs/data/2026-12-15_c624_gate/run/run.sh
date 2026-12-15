#!/usr/bin/env bash
# run.sh: C624's offline gate (Q1109) on recorded data, CPU only, standard-library Python.
#   FN80=<folder with FN80's dump-d3-1.jsonl ... dump-d7-1.jsonl>  (FN80's raw dumps, 2026-11-11)
#   R258=<R258's dump_t.jsonl.gz>                                    (R258's arm t, 2026-11-30)
#   R247=<R247's agent/res folder>  HOP=<hop_speedup's run folder, holding agent-c4/ and agent-mbd/>
#   C1118=<C1118's agent/res folder>  OUT=<output folder>  [SLIM=<folder for the slim step files>]
#   bash run.sh
# With SLIM_IN=<folder of slim step files> in place of FN80 and R258 it reruns the dump tables from the published copies.
set -euo pipefail
: "${R247:?}" "${HOP:?}" "${C1118:?}" "${OUT:?}"
here=$(cd "$(dirname "$0")" && pwd)
args=()
if [ -n "${SLIM_IN:-}" ]; then
  for n in 3 4 5 6 7; do args+=(--dump "fn80-d$n=$SLIM_IN/fn80-d$n.jsonl.gz"); done
  args+=(--dump "r258=$SLIM_IN/r258.jsonl.gz")
else
  : "${FN80:?}" "${R258:?}"
  for n in 3 4 5 6 7; do args+=(--dump "fn80-d$n=$FN80/dump-d$n-1.jsonl"); done
  args+=(--dump "r258=$R258")
  [ -n "${SLIM:-}" ] && args+=(--slim "$SLIM")
fi
for x in pre c05 pre2 c052; do args+=(--agent "r247-$x=$R247/$x"); done
for x in c4 c42 pre pre2; do args+=(--agent "hop-c4-$x=$HOP/agent-c4/out/agent/res/$x"); done
for x in mbd mbd2 pre pre2; do args+=(--agent "hop-mbd-$x=$HOP/agent-mbd/out/agent/res/$x"); done
args+=(--agent "c1118-mbdnew=$C1118/mbdnew")
python3 -I "$here/c624_gate.py" --out "$OUT" "${args[@]}" --cond fn80-d4,fn80-d5,fn80-d6,fn80-d7
