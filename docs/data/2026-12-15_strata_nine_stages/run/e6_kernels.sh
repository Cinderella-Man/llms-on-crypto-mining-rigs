#!/bin/bash
# Kernels per decode window of Strata's main engine with its Pascal code paths (STRATA_EMULATE_CC=61), three stages
# on the quality machine's cards, under Nsight Systems (CUDA trace, graph nodes traced one by one). Two traced runs on the same 4,096
# prompt: one generating 1 token, one generating 129; the difference in kernel launches over the second run's extra
# windows (128 tokens less the drafts accepted) is the kernels a window launches. A count, not a time: launches are
# what a P106 pays a fixed cost for (about 2 us each in a graph, C140).
#   e6_kernels.sh EXE LABEL
set -u
EXE=${1:?}; LABEL=${2:?}
B=${WORK:?WORK=<a work folder on a fast disk>}
M=$B/models/swift_q2_0/Swift-Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00003.gguf
R=$B/runs/$LABEL; rm -rf "$R"; mkdir -p "$R"
until mkdir ${LOCK:-$WORK/.lock} 2>/dev/null; do sleep 15; done
echo "strata-p106 kernel count $(date +%F_%T) $LABEL" > ${LOCK:-$WORK/.lock}/owner
trap 'rm -rf ${LOCK:-$WORK/.lock}' EXIT
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 STRATA_EMULATE_CC=61 CUDA_CACHE_MAXSIZE=4294967296
export LD_LIBRARY_PATH=/usr/local/cuda-12.9/lib64:/usr/local/cuda-12.9/targets/x86_64-linux/lib
ARGS="--pack $B/pack-swift-q2_0 --native $M --expert-profile $B/src-0231/terminal/data/expert-profile.bin
  --expert-cache auto --mmap-experts --conversation-cache-mib 0 --prompt-cache 0 --pcie-frac 0 --adapt-every 0
  --vram-reserve-mib 500 --spec 4 --prefill 512 --ple-io direct --max-context 16384 --layer-split 16,32 --split-device 1,2"
for gen in 1 129; do
  timeout 1800 nsys profile -t cuda --cuda-graph-trace=node -s none --cpuctxsw=none --force-overwrite true \
    -o "$R/trace-g$gen" python3 -I $B/run/run_strata.py "$R/g$gen" "$EXE" ${IDS:?IDS=<a file of comma-separated token ids of real text>} \
    --sizes 4096:1 --gen $gen -- $ARGS > "$R/g$gen.out" 2>&1
  nsys stats -q --report cuda_gpu_kern_sum --format csv "$R/trace-g$gen.nsys-rep" > "$R/kern-g$gen.csv" 2>"$R/kern-g$gen.err"
done
python3 -I - "$R" <<'EOF'
import csv, json, sys
R = sys.argv[1]
def kern(g):
    rows = list(csv.DictReader(l for l in open(f"{R}/kern-g{g}.csv") if l.strip() and not l.startswith("Processing")))
    inst = {r["Name"]: int(r["Instances"]) for r in rows}
    return inst
a, b = kern(1), kern(129)
done = json.loads(open(f"{R}/g129/results.jsonl").readline())["done"].split()
gen, acc = int(done[1]), int(done[6])
windows = (gen - 1) - acc
delta = {k: b.get(k, 0) - a.get(k, 0) for k in set(a) | set(b)}
total = sum(delta.values())
with open(f"{R}/summary.txt", "w") as o:
    o.write(f"kernel launches: gen 1 {sum(a.values())}, gen 129 {sum(b.values())}, difference {total}\n")
    o.write(f"gen 129: {gen} tokens, drafts accepted {acc}, extra windows {windows}\n")
    o.write(f"kernels per window: {total / windows:.1f}\n\ntop kernels per window:\n")
    for k, v in sorted(delta.items(), key=lambda kv: -kv[1])[:40]:
        o.write(f"{v / windows:8.2f}  {k[:150]}\n")
print(open(f"{R}/summary.txt").read())
EOF
