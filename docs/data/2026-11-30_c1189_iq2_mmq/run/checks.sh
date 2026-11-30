#!/usr/bin/env bash
# C1189's checks on one CUDA GPU: test-backend-ops MUL_MAT, MUL_MAT_ID and MUL_MAT_VEC_FUSION against the CPU, the
# switch GGML_CUDA_MMQ_IQ2_PRMT unset and on, and which kernels one IQ2 expert product launches.
#
#   BIN_A=<build A>/bin BIN_B=<build B>/bin OUT=<log folder> bash checks.sh
#
# Build A: build.sh with ARCHS="61-virtual;70" (on a V100 its sm_70 machine code runs; plain products of 64 or more
#   tokens go to cuBLAS there, expert products and smaller ones take MMQ).
# Build B: build.sh with ARCHS="61-virtual" FORCE_MMQ=1: the P106's compute-6.1 PTX, which the driver JIT-compiles
#   because the build has no other code for the card, with MMQ at every product size and on the DP4A tile table, as a
#   P106 picks them. Before Turing, MMQ's integer path is DP4A on both cards.
# GGML_CUDA_MMQ_IQ2_PRMT=2 sends IQ2_XXS's, IQ2_XS's and IQ2_S's prompt products to the PRMT kernels on any NVIDIA GPU;
#   1 is compute 6.1 only, so on a V100 it leaves them off. GGML_CUDA_MMQ_J64_I64=2 (with build B's DP4A table) sends the
#   49- to 64-column launches of IQ2_XXS to its 64-row J=64 copy, which has a PRMT twin.
# Set CUDA_CACHE_PATH and CUDA_CACHE_MAXSIZE to keep the driver's JIT cache next to the work, and TMPDIR for nsys.
# STEPS (default all): a_mm a_off a_on b_mm b_off b_on b_j64 trace. NSYS: the nsys binary (default nsys).
set -u
: "${BIN_A:?}" "${BIN_B:?}" "${OUT:?}"
mkdir -p "$OUT"
OPS=MUL_MAT,MUL_MAT_ID,MUL_MAT_VEC_FUSION
IQ2='type_a=iq2_|type=iq2_'
IQ2XXS='type_a=iq2_xxs|type=iq2_xxs'
STEPS=${STEPS:-a_mm a_off a_on b_mm b_off b_on b_j64 trace}
NSYS=${NSYS:-nsys}
UNSET=(-u GGML_CUDA_MMQ_IQ2_PRMT -u GGML_CUDA_MMQ_J64_I64)

# name, then the command (environment assignments first); one summary line per run: exit code, time, the pass count,
# FAIL lines, and how many times the PRMT kernels' first-launch log line appears
run() {
    local name=$1; shift
    local t0=$SECONDS
    env "$@" > "$OUT/$name.log" 2>&1
    local rc=$?
    local passed fails prmt
    passed=$(grep -E '^ *[0-9]+/[0-9]+ tests passed' "$OUT/$name.log" | tail -1 | sed 's/^ *//')
    fails=$(grep -c 'FAIL' "$OUT/$name.log")
    prmt=$(grep -c 'with the PRMT tile loader\|with GGML_CUDA_MMQ_IQ2_PRMT: first launch' "$OUT/$name.log")
    printf '%s\texit %d\t%d s\t%s\tFAIL lines %d\tPRMT log lines %d\n' "$name" "$rc" $((SECONDS - t0)) "$passed" "$fails" "$prmt" \
        | tee -a "$OUT/summary.tsv"
}

# name, build's bin folder, the case, then environment assignments: the kernels and CUDA calls of one expert product,
# by name and count only
trace() {
    local name=$1 bin=$2 case=$3; shift 3
    rm -f "$OUT/$name.nsys-rep" "$OUT/$name.sqlite"
    env "$@" "$NSYS" profile -t cuda -o "$OUT/$name" "$bin/test-backend-ops" -b CUDA0 -o MUL_MAT_ID -p "$case" \
        > "$OUT/$name.log" 2>&1
    echo "exit $?" >> "$OUT/$name.log"
    "$NSYS" stats -q -r cuda_gpu_kern_sum,cuda_api_sum -f csv -o "$OUT/$name" "$OUT/$name.nsys-rep" >> "$OUT/$name.log" 2>&1
    rm -f "$OUT/$name.nsys-rep" "$OUT/$name.sqlite"
}

for step in $STEPS; do
    case $step in
        # the switch unset: every type's MUL_MAT cases (the CPU reference, built without AVX as for the rig, takes over
        # an hour for every type's MUL_MAT_ID cases, which C1179 ran on the base's kernels), and the IQ2 types'
        # MUL_MAT_ID and MUL_MAT_VEC_FUSION cases
        a_mm)  run a_mm  "${UNSET[@]}" "$BIN_A/test-backend-ops" -b CUDA0 -o MUL_MAT ;;
        a_off) run a_off "${UNSET[@]}" "$BIN_A/test-backend-ops" -b CUDA0 -o MUL_MAT_ID,MUL_MAT_VEC_FUSION -p "$IQ2" ;;
        b_mm)  run b_mm  "${UNSET[@]}" "$BIN_B/test-backend-ops" -b CUDA0 -o MUL_MAT ;;
        b_off) run b_off "${UNSET[@]}" "$BIN_B/test-backend-ops" -b CUDA0 -o MUL_MAT_ID,MUL_MAT_VEC_FUSION -p "$IQ2" ;;
        # the IQ2 types, the switch on
        a_on)  run a_on -u GGML_CUDA_MMQ_J64_I64 GGML_CUDA_MMQ_IQ2_PRMT=2 "$BIN_A/test-backend-ops" -b CUDA0 -o "$OPS" -p "$IQ2" ;;
        b_on)  run b_on -u GGML_CUDA_MMQ_J64_I64 GGML_CUDA_MMQ_IQ2_PRMT=2 "$BIN_B/test-backend-ops" -b CUDA0 -o "$OPS" -p "$IQ2" ;;
        # IQ2_XXS with the 64-row J=64 copy: without the switch (upstream's loader) and with it (the PRMT twin)
        b_j64)
            run b_j64_off -u GGML_CUDA_MMQ_IQ2_PRMT GGML_CUDA_MMQ_J64_I64=2 "$BIN_B/test-backend-ops" -b CUDA0 -o "$OPS" -p "$IQ2XXS"
            run b_j64_on  GGML_CUDA_MMQ_IQ2_PRMT=2 GGML_CUDA_MMQ_J64_I64=2 "$BIN_B/test-backend-ops" -b CUDA0 -o "$OPS" -p "$IQ2XXS"
            ;;
        # one 512-token expert product per type (Qwen3.8-Flash-Next's routed gate/up shape) on build B, unset and on
        trace)
            for t in iq2_xxs iq2_xs iq2_s; do
                c="type_a=$t,type_b=f32,n_mats=32,n_used=10,b=0,m=640,n=512,k=2560,"
                trace "b_trace_${t}_off" "$BIN_B" "$c" "${UNSET[@]}"
                trace "b_trace_${t}_on"  "$BIN_B" "$c" -u GGML_CUDA_MMQ_J64_I64 GGML_CUDA_MMQ_IQ2_PRMT=2
            done
            ;;
        *) echo "unknown step $step" >&2; exit 2 ;;
    esac
done
