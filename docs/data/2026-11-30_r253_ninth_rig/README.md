# R253: Q996's S on a P106, and the host's part of a tensor-split token (2026-11-30)

Registry [Q996](../../../quants/experiments.md) asks whether tensor split can pay on this rig. In a tensor split each of
the nine cards holds a share of every weight matrix, runs its share, and the cards add up their partial results (an
all-reduce) twice a layer. It lost badly on Qwen3.6-35B-A3B on 2026-11-28
([2026-11-28_hop_speedup](../2026-11-28_hop_speedup/README.md#tensor-split-on-qwen36-35b-a3b-rig-1-20212057)):
prompts 2.6 and 7.1 times slower, generation 35 % slower. This run measures the two numbers that decide whether
engine work on it is worth doing:

- **(a) S, the kernels alone:** how much faster one layer's weight products run on one P106 at the share the fork's
  split rule gives the busiest of nine cards, against the whole layer on one card. The bench is C1221's
  ([2026-11-30_c1221_ninth_bench](../2026-11-30_c1221_ninth_bench/README.md)): 144 `test-backend-ops` cases, one
  Flash-Next and one Qwen3.6 layer of each kind, at 1, 4 and 256 tokens, the L2 cache kept cold.
- **(b) the host's part:** Qwen3.6-35B-A3B generation in tensor split with CUDA graphs on and off, layer split as the
  control, and each card's busy share from a card log during the timed runs.

The rule set before the run (with Q996's bench, 2026-11-28): S several times over with the host the limit keeps tensor
split open (Q1949, rules for Flash-Next's copied weights); otherwise the track closes.

## The answer

**S is about 2, not several times, so the tensor-split track closes.** One token's weight products over a whole
Qwen3.6-35B-A3B take 17.44 ms on one card and 8.46 ms on the busiest card of nine (S 2.06); Flash-Next's est. 38.81
and 20.65 ms (1.88). The best layer reaches 2.99 (Flash-Next's GDN layer at 256 tokens), and no layer passes 2.28 for
one token. At S = 2.06 the split saves 8.98 ms of products a Qwen3.6 token, while its 80 all-reduces cost est. 23 to
33 ms through NCCL and about 8.6 ms even through the star exchange of 2026-11-28 (107.72 µs a call). Part (b) shows
that the host is not what limits tensor split either: with CUDA graphs on (the default) every card runs a kernel for
92 to 94 % of a tensor-split token, the busiest card idle 3.09 ms of 48.61; the token goes to the cards' work and,
est., mostly to NCCL's all-reduces through host memory. By the rule set before the run, Q1949 (Flash-Next's
tensor-split rules), Q1970 and Q1940 are parked and Q996 is done.

## Part (a): the kernels alone (rig 1, card 0, 15:56:03–15:59:16)

One P106-090 of rig 1 at stock, nothing else running on the rig, `run/rig_perf.sh` of C1221's folder with the
bundle `c1221-ninth-bench-81b809e0b.tar.gz` (md5 `285942ad6ff11ae62310450ee68106c4`, `test-backend-ops` of fork branch
`pascal-p106-v5-ninth-bench` `81b809e0b`): the v5 Flash-Next preset's kernel switches, CUDA graphs as the preset runs
them, random bytes for the quantized weights. 144 of 144 cases timed, exit 0, 3 min 13 s. Each time is one run of the
product, the mean over at least 60 runs (`n_runs` in the raw TSV).

### Per layer

S = the sum of a layer's weight products in full on one card, over the busiest card's sum at its shares (products the
split leaves whole run in full on every card; [layers.tsv](layers.tsv), per product [products.tsv](products.tsv)):

| Layer | 1 token: whole / busiest, µs | S | 4 tokens: whole / busiest, µs | S | 256 tokens: whole / busiest, µs | S | S by bytes, 1 token (C1221, est.) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flash-Next GDN (25) | 816.52 / 396.33 | 2.06 | 1,274.90 / 608.78 | 2.09 | 63,910.40 / 21,401.68 | 2.99 | 1.88 |
| Flash-Next attention (19) | 784.87 / 531.51 | 1.48 | 1,297.19 / 737.24 | 1.76 | 63,832.84 / 25,423.98 | 2.51 | 1.44 |
| Qwen3.6 GDN (0) | 448.79 / 196.45 | 2.28 | 2,949.79 / 1,238.44 | 2.38 | 21,809.66 / 10,123.25 | 2.15 | 3.26 |
| Qwen3.6 attention (3) | 397.39 / 256.48 | 1.55 | 2,777.23 / 1,489.17 | 1.86 | 20,858.05 / 11,231.13 | 1.86 | 1.80 |

### Per token, all layers

The layers summed by kind ([model.tsv](model.tsv), `run/model_s.py`): Qwen3.6-35B-A3B has 30 GDN and 10 attention
layers, each kind with the same types and shapes throughout, so its sums are exact for the products; Flash-Next has 36
GDN and 12 attention layers whose types vary, so its sums take layers 25 and 19 for every layer of their kind (est.).

| Model | Tokens | Whole layers on one card, ms | Busiest card of nine, ms | S |
|---|---:|---:|---:|---:|
| Qwen3.6-35B-A3B Q4_K_M | 1 | 17.44 | 8.46 | 2.06 |
| | 4 | 116.27 | 52.04 | 2.23 |
| | 256 | 862.87 | 416.01 | 2.07 |
| Flash-Next (Swift GSQ-RCO Q2_0), est. | 1 | 38.81 | 20.65 | 1.88 |
| | 4 | 61.46 | 30.76 | 2.00 |
| | 256 | 3,066.77 | 1,075.55 | 2.85 |

### Why S stays near 2

- **Shares the split leaves whole.** Flash-Next's hyper-connection matrices, router and shared expert run in full on
  every card: 264.24 of the busiest card's 396.33 µs in its GDN layer at one token. Q1949 would cut some of
  them, but they are a third or more of the time either way.
- **Halves, not ninths.** Qwen3.6's routed experts (Q4_K, 256-row steps) and its attention (2 KV heads) go to 2 cards
  of 9, the same two in an attention layer: there the busiest card runs 256.48 of the layer's 397.39 µs.
- **Small shares run less efficiently.** A share's time falls more slowly than its rows: Qwen3.6's GDN `attn_qkv`
  (Q8_0, 2,048 × 8,192) takes 122.68 µs whole and 20.82 at the 1,024 rows of an eighth (5.89 times faster for 8
  times fewer rows); `attn_k` at half its rows 9.92 against 13.41 µs (1.35 times for 2).
- So the measured S sits near C1221's byte estimate where the split work is large (Flash-Next), and below it on
  Qwen3.6's GDN layer, whose eighths are small (2.28 against 3.26 by bytes).

### Q1970: the experts' cards offset from the attention's

Shifting the routed experts' per-card pattern against the rest of the layer, the best shift for each layer
([offset.tsv](offset.tsv), from the same times): Qwen3.6's attention layer at one token 256.48 → 180.33 µs on the
busiest card (S 1.55 → 2.20), its GDN layer 196.45 → 181.72 (2.28 → 2.47), Flash-Next's attention layer 531.51 →
479.24 (1.48 → 1.64), its GDN layer unchanged. Per token: Qwen3.6 S 2.06 → 2.40 at one token, 2.23 → 2.50 at 4,
2.07 → 2.23 at 256; Flash-Next est. 1.88 → 1.94, 2.00 → 2.15, 2.85 → 3.02. It does not make S several times.

### A side finding: Qwen3.6's 4-token products

At 4 tokens (a three-draft verify) Qwen3.6's products take 6.7 times their one-token time (116.27 against 17.44 ms a
token), Flash-Next's 1.6 times (est. 61.46 against 38.81). The two kernels behind it: the Q4_K expert products
(`MUL_MAT_ID`, 2,048 × 512 an expert) 633.91 µs at 4 tokens against 42.60 at one (14.9 times, for est. 3.8 times the experts
read; Flash-Next's Q2_0 experts 195.76 against 53.34, 3.7 times), and the Q8_0 dense products (2,048 × 8,192) 450.54
against 122.68 µs (3.7 times; Flash-Next's Q3_K `attn_qkv` with its Pascal multi-token kernel 158.77 against 184.81).
The bench ran the v5 Flash-Next preset's kernel switches, whose multi-token switches name Q3_K, Q5_K and Q6_K, not Q8_0
or Q4_K; which kernel Qwen3.6's two types took is not known yet. New registry row Q1971 (C1224).

## Part (b): the host's part of Qwen3.6's tensor-split token (rig 1, 16:00–16:28)

Qwen3.6-35B-A3B Q4_K_M (19.01 GiB) on the nine cards of rig 1 at stock, the build and arguments of the 2026-11-28 run
(`llama-bench` of fork branch `pascal-p106-v5-tp-drmshare` `41d48f303` with NCCL 2.32.6, md5
`f59f8c03f89efda64953b550acaa5db2`; `-ngl 99 -fa 1 -lm dio -ts 1/1/1/1/1/1/1/1/1`, the fused GDN steps off, the
all-reduce through NCCL), generation only: tg32 (that run's test) and tg256, 3 repetitions each, one model load an
arm. [run/tensor_host.sh](run/tensor_host.sh) logs every card once a second with `nvidia-smi` (utilization: the share
of the second in which a kernel ran) and time-stamps `llama-bench`'s progress lines, so
[run/host_share.py](run/host_share.py) takes each card's busy share over tg256's three timed runs alone (30 to 63
samples a card; tg32's runs last 4 to 8 s, too short for a once-a-second log). Every number is one load's mean of 3
repetitions ([host_share.tsv](host_share.tsv)).

| Arm | tg32 tok/s | tg256 tok/s | ms a token (tg256) | Cards busy (tg256), % of the token | Busiest card busy / idle, ms a token | SM clock in the window |
|---|---:|---:|---:|---|---:|---|
| layer split, CUDA graphs on | 25.49 ± 0.03 | 25.87 ± 0.01 | 38.65 | cards 0–7 7.5 to 10.0 each, card 8 26.9; 98.1 summed | 10.41 / 28.25 | 1,354 MHz (base) on every card |
| layer split, graphs off | 23.96 ± 0.06 | 24.13 ± 0.01 | 41.44 | cards 0–7 7.2 to 10.2, card 8 26.1; 98.8 summed | 10.83 / 30.61 | 1,354 MHz |
| tensor split, CUDA graphs on | 18.38 ± 2.49 | 20.57 ± 0.20 | 48.61 | every card 92.2 to 93.6 | 45.52 / 3.09 | 1,847 to 1,911 MHz |
| tensor split, graphs off | 11.82 ± 0.01 | 12.14 ± 0.01 | 82.37 | every card 58.3 to 63.1 | 51.95 / 30.42 | 1,847 to 1,911 MHz |

**The card log costs nothing measurable.** The same script with `CARDLOG=0` right after (16:19–16:28, layer and tensor
split, graphs on; [host_share_nolog.tsv](host_share_nolog.tsv)): layer split tg32 25.57 ± 0.11 and tg256 25.86 ± 0.01
tok/s against 25.49 and 25.87 with the log, tensor split 18.30 ± 2.53 and 20.54 ± 0.20 against 18.38 and 20.57.

- **With CUDA graphs (the default) the host is not the limit.** In tensor split every card runs a kernel for 92 to
  94 % of the token: the busiest card is idle 3.09 ms of 48.61. The time is on the cards.
- **What the cards do in that time, est.:** the weight products 8.46 ms on the busiest card (part a, one token), and
  NCCL's all-reduce kernels, which run while they wait for the other cards' parts through host memory: 80 a token
  (two a layer) of 2,048 values, which NCCL's own bench on these cards (2026-11-28) put at 293.48 µs for 4,096 B (BF16)
  and 409.87 for 8,192 B (F32's size), so about 23 to 33 ms. The rest are the layers' other operations (attention, the
  GDN recurrence, norms, routing). So the exchange, not the host and not the kernels, sets a tensor-split token here.
- **Without graphs the host would be the limit:** its launches for nine cards add 33.76 ms a token in tensor split
  (82.37 against 48.61), against 2.79 in layer split (41.44 against 38.65), and every card then idles about 30 ms a
  token. Graphs already remove that.
- **Layer split at base clock.** Each card works about a ninth of the token in layer split, and its clock stays at
  the 1,354 MHz base through the generation runs; in tensor split the cards run 92 % of the time and boost to 1,847 to
  1,911 MHz. Tensor split is still 20.5 % slower (tg256). On 2026-11-28 layer split's tg32 read 28.22 ± 1.43 tok/s
  after two prompt tests in the same load, against 25.49 here with generation alone (est.: the cards still boosted
  from the prompts there; the card log is not the cause, as the control shows).

## Files

| File | What it is |
|---|---|
| [layers.tsv](layers.tsv) | per layer and token count: the whole layer on one card, each card's sum at its shares, the busiest card, S (`s_table.py` of C1221's folder) |
| [products.tsv](products.tsv) | per product and token count: the full time, the busiest card's share time, their ratio (`s_table.py`) |
| [model.tsv](model.tsv) | per model and token count: all layers on one card against the busiest cards, S, and S with Q1970's best offset (`run/model_s.py`) |
| [offset.tsv](offset.tsv) | per layer and token count: the busiest card for each shift of the routed experts' pattern, and the best shift (`run/model_s.py`) |
| [perf.tsv.gz](perf.tsv.gz) | the rig's 144 timings as `test-backend-ops` wrote them (`run/tbo_sql.py` of the SQL output), one row a case |
| [host_share.tsv](host_share.tsv) | part (b): per arm and test, tok/s, the token time, each card's busy share in the timed runs, the busiest card's busy and idle ms a token (`run/host_share.py`) |
| [host_share_nolog.tsv](host_share_nolog.tsv) | part (b)'s control without the card log (`CARDLOG=0`): the speeds alone |
| [run/tensor_host.sh](run/tensor_host.sh) | part (b) on the rig: four `llama-bench` arms with a card log |
| [run/host_share.py](run/host_share.py) | part (b)'s table from the arms' outputs and card logs |
| [run/model_s.py](run/model_s.py) | the per-token sums and Q1970's offset estimate from the rig's timings |

## Commands

```bash
# part (a): C1221's bundle unpacked on the rig, one P106, nothing else running
BIN=$WORK/c1221-ninth-bench-81b809e0b/bin OUT=$WORK/out GPU=0 timeout 3700 \
    bash docs/data/2026-11-30_c1221_ninth_bench/run/rig_perf.sh
# on any machine, from the copied out/perf.sql
B=docs/data/2026-11-30_c1221_ninth_bench
python3 -I $B/run/tbo_sql.py perf.sql > perf.tsv
python3 -I $B/run/s_table.py perf.tsv $B docs/data/2026-11-30_r253_ninth_rig
python3 -I docs/data/2026-11-30_r253_ninth_rig/run/model_s.py perf.tsv $B docs/data/2026-11-30_r253_ninth_rig
# part (b), from a machine that runs only ssh and tar; BENCH_BIN = llama-bench of fork pascal-p106-v5-tp-drmshare
# 41d48f303 built with NCCL 2.32.6 (scripts/build_llamacpp_docker.sh with NCCL_ROOT), md5 f59f8c03f89efda64953b550acaa5db2
RIG=rig BENCH_BIN=$BIN/llama-bench MODEL=$MODELS/Qwen3.6-35B-A3B-Q4_K_M.gguf OUT=$OUT RDIR=$WORK/r253b \
    bash docs/data/2026-11-30_r253_ninth_rig/run/tensor_host.sh
python3 -I docs/data/2026-11-30_r253_ninth_rig/run/host_share.py $OUT/out > host_share.tsv
# the control without the card log
RIG=rig BENCH_BIN=$BIN/llama-bench MODEL=$MODELS/Qwen3.6-35B-A3B-Q4_K_M.gguf OUT=$OUT2 RDIR=$WORK/r253b \
    ARMS="layer tensor" CARDLOG=0 bash docs/data/2026-11-30_r253_ninth_rig/run/tensor_host.sh
python3 -I docs/data/2026-11-30_r253_ninth_rig/run/host_share.py $OUT2/out layer tensor > host_share_nolog.tsv
```

## Provenance and licence

Timed on one nine-card P106-090 rig at stock clocks (part a on one card). Qwen3.6-35B-A3B Q4_K_M is the owner's copy
of the GGUF (no download); Qwen3.6 is Apache 2.0. The bench's weights are random bytes, so no model weights are used in
part (a). The tables and scripts are MIT, as the rest of this repository.
