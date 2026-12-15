#!/bin/bash
# Two changes to Strata v0.2.31's main engine for the nine-stage test (a P106 rig needs nine stages; the engine stops at
# eight): (1) SplitDrive::kMax 8 -> 16, the layer split's stage arrays (pipe_probe.hpp already holds 16 stages, the
# device tables 16 or more); (2) with STRATA_SPLIT_REPEAT_DEV=1 set, --split-device may name a GPU more than once and
# GPU 0 too, so nine stages can be laid over the quality machine's three cards to check the code path and each stage's memory (on the
# rig every stage has its own card and the variable stays unset).
# Usage: patch_nine_stages.sh <copy of the tree>
set -eu
T=${1:?tree}
F=$T/engine/src/program/generate.cpp
grep -q 'static constexpr int kMax = 8;' "$F"
sed -i 's/    static constexpr int kMax = 8;/    static constexpr int kMax = 16;   \/\/ P106 rig: nine stages (was 8)/' "$F"
grep -q '                ok = split_devs\[i\] > 0 && split_devs\[i\] < n_dev;' "$F"
perl -0pi -e 's/                ok = split_devs\[i\] > 0 && split_devs\[i\] < n_dev;\n                for \(size_t j = 0; ok && j < i; \+\+j\) ok = split_devs\[i\] != split_devs\[j\];/                const bool rep_dev = std::getenv("STRATA_SPLIT_REPEAT_DEV") != nullptr;   \/\/ test only: several stages on one GPU\n                ok = (rep_dev ? split_devs[i] >= 0 : split_devs[i] > 0) && split_devs[i] < n_dev;\n                for (size_t j = 0; ok && !rep_dev && j < i; ++j) ok = split_devs[i] != split_devs[j];/' "$F"
grep -n 'STRATA_SPLIT_REPEAT_DEV\|kMax = 16' "$F"
