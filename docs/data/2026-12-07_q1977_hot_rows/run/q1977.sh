#!/usr/bin/env bash
# q1977.sh: Q1977's run. How many of Flash-Next's n-gram table reads from disk a static set of the table's most-used
# rows (a "hot set", kept on a card) removes, by size, learned on six kinds of text and tested on Flash-Next's own
# agent-check sessions. CPU only, at the lowest priority.
#   MODEL=<shard 1 of a Flash-Next GGUF> TABLE=<the shard holding per_layer_token_embd> \
#   TEST_RUNS=<file listing Flash-Next agent-check run folders> FNPRE_RUNS=<file listing older Flash-Next runs> \
#   AGENT31_RUNS=<file listing Q228's 31 agent-check run folders> SESS86=<Q228's sessions JSONL> \
#   RUN1="<the other sessions JSONLs of agentic data run 1>" CODE_DIRS="<folders of public code>" \
#   TOOL=<repo>/bench/ngram_table BIN=<folder with ple_tok and ple_sim> WORK=<scratch> OUT=<tables> [THREADS=6] \
#   bash q1977.sh
set -euo pipefail
: "${MODEL:?}" "${TABLE:?}" "${TEST_RUNS:?}" "${FNPRE_RUNS:?}" "${AGENT31_RUNS:?}" "${SESS86:?}" "${RUN1:?}"
: "${CODE_DIRS:?}" "${TOOL:?}" "${BIN:?}" "${WORK:?}" "${OUT:?}"
N="nice -n 19"
R="$N python3 -I $TOOL/replay.py"
P="--model $MODEL --table $TABLE"
mkdir -p "$WORK" "$OUT"

# the public code: Python, C, C++, CUDA, JavaScript and TypeScript files under 1 MB, without vendored or minified ones
find $CODE_DIRS -type f \( -name '*.py' -o -name '*.c' -o -name '*.cpp' -o -name '*.h' -o -name '*.hpp' -o -name '*.cu' \
    -o -name '*.cuh' -o -name '*.js' -o -name '*.mjs' -o -name '*.ts' -o -name '*.svelte' \) -size -1024k \
    -not -path '*/vendor/*' -not -path '*/node_modules/*' -not -path '*/site-packages/*' -not -path '*/dist-packages/*' \
    -not -name '*.min.js' | LC_ALL=C sort > "$WORK/code_files.txt"

step() {  # step SET PREPARE-ARGS...: render, tokenize, stream
    local set=$1; shift
    mkdir -p "$WORK/$set"
    echo "== $set $(date +%T)"
    $R prepare $P --out "$WORK/$set" "$@"
    $N "$BIN/ple_tok" "$MODEL" "$WORK/$set/texts.bin" "$WORK/$set/tokens.bin" "${THREADS:-6}" 248044 248046
    $R stream --out "$WORK/$set" --ckpts 4
    rm -f "$WORK/$set/texts.bin"
}
# the test: Flash-Next's own agent-check sessions from 2026-11-16 on, each trace once, each arm (server load) a run
# shellcheck disable=SC2046
step test --dedupe --run-by-arm --since 2026-11-16 $(cat "$TEST_RUNS")
# learning text; every session rendered once, at its last request
# shellcheck disable=SC2046
step fnpre --last-only --dedupe --run-by-arm --until 2026-11-15 $(cat "$FNPRE_RUNS")
# shellcheck disable=SC2046
step agent31 --last-only $(cat "$AGENT31_RUNS")
step sess86 --last-only --sessions "$SESS86"
# shellcheck disable=SC2086
step run1 --last-only --sessions $RUN1
step code --texts "$WORK/code_files.txt"

# Q228's tables for the test sessions (the check of the hash's second implementation runs here)
$R check --out "$WORK/test" --n 20000
mkdir -p "$OUT/test"
$N "$BIN/ple_sim" "$WORK/test" "$OUT/test" "$WORK/agent31"
$R report --out "$WORK/test" --tables "$OUT/test"
cp "$WORK/test/params.txt" "$WORK/test/traces.tsv" "$WORK/test/requests.tsv" "$WORK/test/render.tsv" "$OUT/test/"

# the hot sets
cat > "$WORK/hot.conf" <<CONF
test $WORK/test
source agent31 $WORK/agent31
source sess86 $WORK/sess86
source run1 $WORK/run1
source code $WORK/code
source fnpre $WORK/fnpre
source fnv5 test
set agent31 count agent31
set agent31-df df agent31
set sess86 count sess86
set run1 count sess86+run1
set run1-df df sess86+run1
set code count code
set code-df df code
set fnpre count fnpre
set fnpre-df df fnpre
set fnv5 count fnv5
set fnv5-df df fnv5
set generic count sess86+run1+code
set generic-df df sess86+run1+code
set all count agent31+sess86+run1+code+fnpre+fnv5
set all-df df agent31+sess86+run1+code+fnpre+fnv5
set random random
set oracle oracle-count
set oracle-df oracle-df
sizes 0 0.1 0.25 0.5 0.8 1.5 3 7 12
caches 768 2048
threads ${THREADS:-6}
CONF
mkdir -p "$OUT/hot"
cp "$WORK/hot.conf" "$OUT/hot/"
$N "$BIN/ple_sim" --hot "$WORK/hot.conf" "$OUT/hot"
for set in test fnpre agent31 sess86 run1; do  # code's sessions are file paths: only its counts are kept
    cp "$WORK/$set/requests.tsv" "$OUT/hot/requests_$set.tsv"
    cut -f1-3,5,6 "$WORK/$set/traces.tsv" > "$OUT/hot/traces_$set.tsv"
done
$R hot-report --tables "$OUT/hot"
echo "== done $(date +%T)"
