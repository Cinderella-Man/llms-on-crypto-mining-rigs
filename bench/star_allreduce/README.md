# star_allreduce: an all-reduce through pinned host memory, driven by the cards

For boards whose cards cannot reach each other (no peer-to-peer: the P106 mining rig's switches and chipset drop such
traffic), an all-reduce has to go through host memory. NCCL does that as a ring of 2 (N − 1) steps; on nine P106 cards
its smallest all-reduce takes about 290 µs (`docs/data/2026-11-28_hop_speedup/`). This bench measures the other
design: a star with two legs.

Each card runs one persistent kernel. Per round every block of every card writes its slice of the card's partial
result into mapped pinned host memory and raises a flag; one host thread waits for all flags, sums the partials and
raises a result flag; every block reads the sum back and checks it. The time of a round is the gap between the host's
consecutive result flags, so it holds the whole exchange.

```bash
OUT=out bash build.sh            # CUDA 12.9 image, compute 6.1 and 8.6, the CUDA runtime static
CUDA_VISIBLE_DEVICES=0,1,2 ./out/star_allreduce -b 5120,20480 -r 2000 -k 4
```

Options: `-b` sizes per card in bytes (default 5,120, 20,480, 81,920, 327,680 and 1,310,720, sent as F32 values),
`-r` timed rounds (default 2,000; at most 200 above 256 KiB), `-w` untimed rounds first (100), `-k` blocks a card
(default 4; all must be resident at once, since they wait for the host). Output, one CSV line per size: cards, bytes,
blocks, rounds, the round's median, p10, p90 and p99 in µs, its mean, the host's summing time (median) and the count of
wrong elements (every element of every round is checked against its exact integer sum).

This is a measurement, not an engine path: a real all-reduce in llama.cpp would issue one round per call inside the
cards' graphs. The rig run is `docs/data/2026-11-28_hop_speedup/run/star.sh`.
