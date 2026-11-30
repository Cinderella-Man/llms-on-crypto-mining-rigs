# The IQ2 types' prompt tiles decoded with PRMT, checked on a V100 (C1189, Q1927; 2026-11-30)

What this is: the code half of registry row Q1927 in [quants/experiments.md](../../../quants/experiments.md), and its
correctness check. Qwen3.8-Flash-Next's better-quality file `gmix-q2` reads prompts slower than `pmix-q2-fast` (Swift
Qwen3.8-Flash-Next Pascal Q2 GGUF). Most of that gap was IQ1_M's ([C1139](../2026-11-26_c1139_gmix_prompt_rig1/README.md),
fixed by [C1179](../2026-11-26_c1179_iq1m_mmq/README.md)); the rest is in MMQ, the fork's batched integer kernel for a
quantized matrix times a batch of tokens. C1139 timed one launch of `gmix-q2`'s IQ2_XXS, IQ2_S and IQ2_XS products at
1.04, 1.06 and 1.20 × Q2_0's at 512 tokens and 1.20, 1.12 and 1.36 × at 64, and once IQ1_M's fix closed the rest of the
gap, [R242](../2026-11-30_r242_gmix_iq1m_rig1/README.md) priced them at est. 371 and 365 ms of an 8,128-token prompt.
Those three types hold about Q2_0's bytes, so the difference is work, and the part of it that differs most from Q2_0's
is the tile loader, which turns each weight's grid value and sign into an int8 before the dot products. This change gives the three loaders the
decoding C1138's multi-token kernels use ([C1146](../2026-11-26_c1146_iq_kernels_rig1/README.md)), one PRMT per
4 weights, behind a switch, `GGML_CUDA_MMQ_IQ2_PRMT`, off by default, on the fork branch `pascal-p106-v5-iq2-mmq-prmt`
(`21c41cb6f`, one commit on `pascal-p106-v5-iq1m-mmq-mtok` `b6e99bd11`, the build rig 1's R242 ran: C1179's IQ1_M MMQ
and C1138's kernels). It was built and checked on one Tesla V100 32 GB: before Turing, MMQ's integer path is DP4A, the
same instructions a P106 runs, and the P106's own compute-6.1 code ran there too. Nothing here is timed; the P106's
time per launch is the rig check's ([below](#what-the-rig-check-needs)).

## Result in plain words

- **The new loaders give exactly upstream's weights.** Every grid entry of the three types with every sign pattern
  (360,448 groups of 8 weights) decodes to the format's values, as the V100's code and as the P106's compute-6.1 code
  ([decode_check.md](decode_check.md)). So with the switch on, the tiles, and the results, are upstream's.
- **The batched products pass both ways.** With `GGML_CUDA_MMQ_IQ2_PRMT=2` every IQ2 test case passes on both builds
  (1,424 of 1,424: plain products, expert products and the gate/up pair, 9 to 512 tokens, Flash-Next's 640 × 2,560
  experts among them), and IQ2_XXS's 621 cases also with the 64-row J=64 tile switch on. With it unset every type's
  `MUL_MAT` case passes on both (5,488 of 5,488). A deliberately wrong decode, compiled into the new kernels only,
  fails all 9 IQ2 expert products it was tried on with the switch on and none with it off: the switch is what reaches
  the new kernels.
- **With the switch off nothing changes.** Every card-code function of the branch is the base's (sm_70 machine code and
  compute-6.1 PTX), but for the Q4_0 and Q4_1 kernels, which the compiler never builds the same way twice (C1179); not
  even a constant moved.
- **The P106's code is smaller where it matters.** In the P106's own machine code (sm_61, from the rig build) every IQ2
  kernel loses 18 to 33 instructions per 8 weights a thread decodes (all but two kernels 24 to 28.5), and IQ2_XXS's
  and IQ2_XS's sign unpacking no longer multiplies. That is static code, not a timing: whether a launch gets nearer Q2_0's
  time is the rig check's (rig 1, R256).

## The change

- **Upstream's loaders.** For each 8 weights they read the grid entry (8 bytes: 8, 25 or 43 each), make a byte mask
  per 4 weights from the sign bits with `__vcmpne4`, and apply it with XOR and `__vsub4`. On compute 6.1 neither
  intrinsic is one instruction, and IQ2_XXS and IQ2_XS first spread their 7 stored sign bits (the eighth is their
  parity) with `unpack_ksigns`, a 32-bit multiply, which Pascal does in three 16-bit XMAD.
- **The PRMT decode** ([mmq-iq2-prmt.cuh](https://github.com/Cinderella-Man/miner-llama/blob/pascal-p106-v5-iq2-mmq-prmt/ggml/src/ggml-cuda/mmq-iq2-prmt.cuh)).
  A weight's int8 is byte (code + 4 · sign) of the 8-byte pair {8, 25, 43, 0, −8, −25, −43, 0}, its code 0, 1 or 2 for
  8, 25 or 43. PRMT picks 4 bytes out of 8 by 4 selector nibbles, so one PRMT gives 4 weights once each weight's code
  and sign sit in one nibble:
  - the codes: one 32-bit word per grid entry, its 8 codes as nibbles in the order (0, 1, 4, 5, 2, 3, 6, 7)
    (`mmq-iq2-prmt-codes.cuh`, 7 KB for the three grids, generated from ggml's grids by `gen_mmq_iq2_prmt_codes.py`);
  - the signs: `(s | s << 6) & 0x3333` puts the sign pairs (0, 1), (4, 5), (2, 3), (6, 7) in four nibbles, a POPC and a
    BFI add IQ2_XXS's and IQ2_XS's eighth sign, and one PRMT over the byte table {0x00, 0x04, 0x40, 0x44} moves each
    pair to bit 2 of its two nibbles, in the codes' order;
  - one OR joins them, one PRMT (`0x3120`) puts the nibbles in natural order, and two PRMT read weights 0 to 3 and
    4 to 7.

  The loaders write exactly the int8 values upstream's do, so the tile, the dot products and the results are the same.
  Only the decode inside each loader's loop changes; the scales and the stores are upstream's lines.
- **Separate kernels.** As `GGML_CUDA_MMQ_J64_I64` (C1024) does for its 64-row tiles, the PRMT loaders exist only in
  new translation units: `template-instances/mmq-instance-iq2prmt-{iq2_xxs,iq2_xs,iq2_s}.cu` and, for IQ2_XXS's
  64-row J=64 copy, `mmq-instance-j64i64-iq2prmt-iq2_xxs.cu`. They define `GGML_CUDA_MMQ_IQ2_PRMT_TU`, which swaps the
  decode in the three loaders; everywhere else the loaders are upstream's, and no line of `mmq.cuh` above the kernel
  moved, so every existing kernel compiles as before. The host functions that launch the kernels have internal linkage
  (`mul_mat_q_switch_J` became `static`), so each unit launches its own copy and the linker never merges the two.
- **The switch.** `GGML_CUDA_MMQ_IQ2_PRMT`: `0` or unset off; `1` on compute 6.1 cards; `2` on any NVIDIA card (for
  tests; Turing and newer take the MMA tile layout, which compiles but no check here ran). `mmq.cu` sends the three
  types' prompt products to `mul_mat_q_case_iq2_prmt` when it is on; the first read and the first product of each type
  log at INFO. HIP and MUSA builds leave the new units empty.
- **Test cases.** `test-backend-ops` gets the cases C1179 gave IQ1_M for each of the three types: `MUL_MAT` at 9, 16,
  17, 32, 48, 63, 64, 65, 128, 129, 256 and 512 columns, 64, 128 and 1,000 rows of 2,560 (the row check) and a broadcast
  batch; `MUL_MAT_ID` at Flash-Next's routed gate/up (2,560 → 640, 10 of 32 experts, with and without a shared input),
  1,000 rows of 1,024 and 10 of 512 experts; the gate/up pair with SWIGLU (`MUL_MAT_VEC_FUSION`).

## The checks

One V100 32 GB (driver 580, CUDA 12.9.2, Ubuntu 24.04), native builds (no Docker) with the rig tarball's CPU flags,
so the CPU reference is the rig build's code ([run/build.sh](run/build.sh)); the same two builds as C1179:

- **Build A**, `CMAKE_CUDA_ARCHITECTURES="61-virtual;70"`: the V100 runs its own sm_70 code, on the tile table of newer
  cards. On a V100, plain products of 64 or more tokens go to cuBLAS; expert products and smaller ones take MMQ.
- **Build B**, `"61-virtual"` with `GGML_CUDA_FORCE_MMQ`: the build holds only the P106's compute-6.1 PTX, so the driver
  JIT-compiles the P106's code, and MMQ takes every product size on the DP4A tile table, as on a P106.

| Check | Result |
|---|---|
| The change's objects alone, before the push | compute-6.1 PTX with MMQ forced, and sm_86 (the MMA tile layout, compile only): no warning |
| Decode, every case ([decode_check.md](decode_check.md)) | 360,448 of 360,448 groups exact, as sm_70 code and as compute-6.1 PTX; with a wrong reorder selector 348,288 wrong |
| Builds | base commit first, then the branch into the same folder (no warning in the objects it rebuilt); build B; the rig tarball |
| A, switch unset, every type: `MUL_MAT` | 5,488 of 5,488 OK (683 not supported), 0 failed |
| A, switch unset, the IQ2 types: `MUL_MAT_ID`, `MUL_MAT_VEC_FUSION` | 480 and 327 OK, 0 failed |
| A, `GGML_CUDA_MMQ_IQ2_PRMT=2`, the IQ2 types | 1,424 of 1,424 OK (617, 480, 327) |
| B, switch unset, every type: `MUL_MAT` | 5,488 of 5,488 OK (683 not supported), 0 failed |
| B, switch unset, the IQ2 types: `MUL_MAT_ID`, `MUL_MAT_VEC_FUSION` | 480 and 327 OK, 0 failed |
| B, `GGML_CUDA_MMQ_IQ2_PRMT=2`, the IQ2 types | 1,424 of 1,424 OK (617, 480, 327) |
| B, `GGML_CUDA_MMQ_J64_I64=2`, IQ2_XXS, switch unset and `2` | 621 of 621 OK each; upstream's 64-row copy ran unset, its PRMT twin with the switch |
| B with a test fault in the PRMT kernels (reorder selector `0x3210`) | the three types' 9-, 64- and 512-token expert products: 9 of 9 OK unset, 0 of 9 with `=2` (ERR about 1.0 against the bound 0.0005); 9 of 9 OK again once restored ([run/fault_check.sh](run/fault_check.sh)) |
| Kernels of one 512-token expert product per type | the same 5 launches unset and on ([traces.md](traces.md)) |
| Card code, branch against base | every function the same but the compiler's noise in Q4_0 and Q4_1 ([below](#the-card-code)) |
| The P106's machine code of each IQ2 kernel | 18 to 33 instructions fewer per 8 weights decoded ([below](#the-p106s-machine-code)) |

Every run is a row of [checks.tsv](checks.tsv). Each run with the switch on logged the first product of each type with
the PRMT loader; none unset did.

## The card code

Build A's objects of the base commit and of the branch, built one after the other into the same folder, compared
function by function in the V100's sm_70 machine code and the P106's compute-6.1 PTX
([run/code_check.sh](run/code_check.sh), [run/code_compare.py](run/code_compare.py)), as C1179 did. Of 10,330 functions
in both builds:

| | machine code (sm_70) | PTX (compute 6.1) |
|---|---|---|
| the same | 10,313 | 10,298 |
| differ only in constants | 0 | 0 |
| differ otherwise | 17 | 32 |
| new (the PRMT kernels: 96 per type, 6 in IQ2_XXS's 64-row copy) | 294 | 294 |

- **Every difference is in the Q4_0 and Q4_1 MMQ objects** and their 64-row copies ([code_changed.tsv](code_changed.tsv)),
  which nvcc does not compile the same way twice from the same source (C1179's repro check, row C1192). The IQ2 types'
  own upstream kernels, `mmq.cu` and every other object are the base's, function for function, and the per-object
  digest says the same object for object.
- No line of `mmq.cuh` above the kernel moved, so the stubs' printed source line (C1179's one constant) did not change.
- Every object's counts are in [code_compare.tsv](code_compare.tsv).

## The P106's machine code

The rig build's (sm_61) objects of upstream's IQ2 kernels and of their PRMT copies, compared kernel by kernel
([run/sass_count.py](run/sass_count.py), [sass_count.tsv](sass_count.tsv)). Static instruction counts of each whole
kernel; "decodes" are the 8-weight groups one thread decodes per tile load in that kernel (each PRMT decode is four
PRMT); the saving per 8 weights is the difference over those decodes. Kernels without the row check, five of the tile
widths (every kernel is in the TSV):

| Tile width J | IQ2_XXS | PRMT | per 8 weights | IQ2_XS | PRMT | per 8 weights | IQ2_S | PRMT | per 8 weights | Q2_0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 8 | 1,164 | 1,032 | 33.0 | 834 | 732 | 25.5 | 834 | 732 | 25.5 | 1,104 |
| 16 | 750 | 642 | 27.0 | 780 | 672 | 27.0 | 774 | 666 | 27.0 | 726 |
| 32 | 894 | 792 | 25.5 | 942 | 828 | 28.5 | 930 | 834 | 24.0 | 870 |
| 48 | 1,056 | 948 | 27.0 | 1,116 | 1,002 | 28.5 | 1,110 | 1,002 | 27.0 | 1,026 |
| 64 | 1,968 | 1,752 | 27.0 | 1,260 | 1,146 | 28.5 | 1,254 | 1,152 | 25.5 | 1,872 |

- IQ2_XXS's J=64 kernel decodes twice as many groups per thread: its DP4A tile has 128 rows, the Q8_0_16 types' 64.
  IQ2_XXS's 64-row copy (`GGML_CUDA_MMQ_J64_I64`) goes from 1,182 to 1,074.
- IQ2_XXS and IQ2_XS also lose about 6 XMAD per decode (23 to 25 in the kernels with 4 decodes, 47 and 51 in IQ2_XXS's
  J=64 ones), upstream's sign unpacking among them: a 32-bit multiply is three XMAD on Pascal. IQ2_S's never had one.
- The largest and the smallest saving are IQ2_XXS's two J=8 kernels: 33 instructions per 8 weights without the row check,
  18 with it (both copies of upstream's have 1,164 instructions there). Every other kernel saves 24 to 28.5.
- Upstream's decode of 8 weights is two sign masks (`__vcmpne4`), two XOR and two `__vsub4` (several instructions each
  on Pascal) plus, for IQ2_XXS and IQ2_XS, the parity and the multiply; the PRMT decode is est. 11 instructions by its
  source. The counts above are static: how much a launch's time moves on a P106 depends on how much of it the loader is.

## What the rig check needs

- **The build.** The branch sits on R242's build (`pascal-p106-v5-iq1m-mmq-mtok`, C1179's IQ1_M MMQ and C1138's IQ fast
  kernels), so the rig needs one tarball for both: `llama.cpp-20261130-21c41cb6f-pascal-p106-v5-iq2-mmq-prmt.tar.gz`,
  built natively on the V100 box by `scripts/build_llamacpp_docker.sh` with `NATIVE=1 TESTS=1 HF_UI_VERSION=b12674`
  (1,720,736,717 bytes, md5 `0bf556246804ca93b19a3b615f9f3e89`; CUDA 12.9.86, gcc 13.3.0, no AVX in its binaries).
- **The switch.** `GGML_CUDA_MMQ_IQ2_PRMT=1` on `gmix-q2`'s arms beside R242's switches (`GGML_CUDA_MMQ_IQ1_M=1`,
  `GGML_CUDA_MTOK_IQ_FAST=2`); unset against `1` in the same build.
- **What to read.** C1139's time per launch of the IQ2_XXS, IQ2_S and IQ2_XS prompt products against Q2_0's in the same
  file, at 512 and 64 tokens, unset and on; the 8,128- and 1,028-token primes; `gmix-q2`'s replies, which should be the
  same both ways (the tiles are the same int8 values).

## Files

| File | What |
|---|---|
| [decode_check.md](decode_check.md) | the exhaustive decode check: every grid entry with every sign pattern, and its test fault |
| [checks.tsv](checks.tsv) | every `test-backend-ops` run: build, switches, ops, cases OK, not supported, failed, seconds, the PRMT log lines |
| [traces.md](traces.md) | the kernels of one 512-token expert product per type, switch unset and on |
| [sass_count.tsv](sass_count.tsv) | the P106's machine code of each IQ2 kernel, upstream's loader against the PRMT one: instructions, PRMT, XMAD |
| [code_compare.tsv](code_compare.tsv) | base against branch, per object and form: functions in both, the same, constant only, otherwise, new |
| [code_changed.tsv](code_changed.tsv) | the functions that differ otherwise (all Q4_0 and Q4_1) |
| [run/iq2_prmt_check.cu](run/iq2_prmt_check.cu) | the exhaustive decode check |
| [run/step0.sh](run/step0.sh) | before the push: the change's objects compiled alone (compute 6.1 and sm_86) and the decode check's test fault |
| [run/fault_check.sh](run/fault_check.sh) | the test fault in build B's PRMT kernels, and the rebuild without it |
| [run/build.sh](run/build.sh) | the native build (CUDA architectures, MMQ forced or not) |
| [run/all.sh](run/all.sh) | the sequence: build A of the base and of the branch, build B, the checks, the rig tarball, the card code |
| [run/checks.sh](run/checks.sh) | the `test-backend-ops` runs and the `nsys` kernel traces |
| [run/code_digest.sh](run/code_digest.sh) | an md5 of each object's machine code and PTX (the per-object view) |
| [run/code_check.sh](run/code_check.sh), [run/code_compare.py](run/code_compare.py) | the function-by-function comparison of base and branch |
| [run/repro_check.sh](run/repro_check.sh) | the same objects compiled twice (C1179's; not run here) |
| [run/sass_count.py](run/sass_count.py) | the instruction counts of the IQ2 kernels' two copies |

## Commands

On the GPU box, as an ordinary user, in a work folder `$WORK` holding a clone of the fork with the branch and its
parent (`git clone --depth 3 --branch pascal-p106-v5-iq1m-mmq-mtok https://github.com/Cinderella-Man/miner-llama $WORK/src`,
then `git -C $WORK/src fetch --depth 3 origin pascal-p106-v5-iq2-mmq-prmt`) and the `run/` scripts plus
`scripts/build_llamacpp_docker.sh` in `$WORK/run`:

```bash
WORK=$WORK CUDA=/usr/local/cuda-12.9 NSYS=/usr/local/cuda-12.9/bin/nsys \
  BASE=b6e99bd11f03fc4a090428121d6a8deee3c6ebf3 BRANCH=21c41cb6fd292922ae4b043060644790a4ea57bb \
  RIG_SCRIPT=$WORK/run/build_llamacpp_docker.sh RIG_REF=fork/pascal-p106-v5-iq2-mmq-prmt HF_UI_VERSION=b12674 \
  timeout 14400 bash $WORK/run/all.sh
```

That ran 16:54 to 18:56 (build A of the base 676 s, the branch into it 287 s, build B 338 s, the rig tarball 692 s
while build B's checks ran, the code check 426 s; 8 jobs at `nice -n 19`). Before it, the decode check and the changed
objects alone ([run/step0.sh](run/step0.sh), on the patch applied to a copy of the base in `$WORK/src-try`):

```bash
nvcc -O3 -std=c++17 -arch=sm_70 -I$WORK/src/ggml/include -I$WORK/src/ggml/src -I$WORK/src/ggml/src/ggml-cuda \
  $WORK/run/iq2_prmt_check.cu -o check_sm_70 && ./check_sm_70     # and -arch=compute_61
WORK=$WORK CUDA=/usr/local/cuda-12.9 bash $WORK/run/step0.sh
```

After it, the test fault and the P106's machine code (from the rig build's objects in `$WORK/rig/src/build`):

```bash
WORK=$WORK CUDA=/usr/local/cuda-12.9 bash $WORK/run/fault_check.sh
o=$WORK/rig/src/build/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/template-instances
for t in iq2_xxs iq2_xs iq2_s; do
  cuobjdump -sass $o/mmq-instance-$t.cu.o > old_$t.sass; cuobjdump -sass $o/mmq-instance-iq2prmt-$t.cu.o > prmt_$t.sass
  python3 -I $WORK/run/sass_count.py old_$t.sass prmt_$t.sass ${t^^}
done
```

## Provenance and licence

Generated here from Miner Llama's sources (MIT, as llama.cpp) and `test-backend-ops`'s random inputs; no model file
was read. The raw logs, the `nsys` reports and the full code dumps are not published; the tables summarize them.
