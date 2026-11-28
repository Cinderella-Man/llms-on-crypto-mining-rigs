# Inkling 2 Mini: our own BF16 and Q8_0 GGUFs from the maker's checkpoint (2026-11-28)

What this is: the maker's own checkpoint of Inkling 2 Mini, downloaded and checked, turned into two GGUF files on a
build machine's processor: a BF16 file, the quality reference for every Inkling file, and a Q8_0 file for the first load
on a P106 rig. Registry row [Q1960](../../../quants/experiments.md) (the first load is Q1954); background:
[the Inkling 2 Mini research note](../../research/notes/inkling2_mini.md).

**Why Q8_0 and not a 4-bit file:** the maker ships its experts in 4-bit NVFP4 (and four layers' experts in 8-bit MXFP8).
Every GGUF re-quantizes a BF16 copy of those weights, so a 4-bit GGUF rounds them a second time, while Q8_0 keeps them
almost exactly. The rig has room for it: est. 33.6 GiB of 52.90 at 131,072 tokens.

## The files

| File | Bytes | md5 | sha256 |
|---|---:|---|---|
| `Inkling-2-Mini-BF16.gguf` | 52,226,509,568 | `e23bbedddb36bf7902f9044ad4809332` | `a27e238e40dc634bdbc80735a15b82d3d84077e4c180e015586fe20f3942c261` |
| `Inkling-2-Mini-Q8_0.gguf` | 27,820,099,328 | `d731c2609dd01b6928bfb0ece5e9f69d` | `cf5315ada5535dfb21b019c168ea418bdd56f1dd29f11961d25affb40fe583af` |

- **The text model only** (architecture `inkling2_loop`, 704 tensors): the converter leaves out the vision encoder and
  the block drafter (`mtp.safetensors`, downloaded with the rest for later).
- **Q8_0:** 226 tensors from BF16 to Q8_0 and 478 small ones kept in F32: 49,795.66 MiB in, 26,519.89 MiB out, 8.5332 bits
  a weight ([tensor_types.tsv](tensor_types.tsv)). The expert down-projections are 1,152 wide, which Q8_0's 32-wide
  blocks hold.
- **Against bartowski's files of the same types** (made with upstream b12600): the BF16 file is 64 bytes smaller and the
  Q8_0 320 bytes smaller than his, the size of a few metadata entries; the hashes differ for that reason.
- **The converter's eight warnings:** the experts of layers 20 to 23 are MXFP8, whose stored scales are one per 32
  values in a row, while the maker's `hf_quant_config.json` lists a block of 32 × 32; the converter uses the stored
  shape (`[1, 32]`), as upstream's does.

## Provenance and licence

- **Source:** [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) at commit
  `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (2026-11-24), Apache 2.0 with the maker's
  [acceptable use policy](https://thinkingmachines.ai/model-acceptable-use-policy/). The four large files matched the
  Hub's SHA-256: `model-00001-of-00001.safetensors` (19,526,019,168 B), `mtp.safetensors` (635,801,416 B),
  `tiktoken/tokenizer.model`, `tokenizer.json`.
- **Converter:** `convert_hf_to_gguf.py` and `conversion/inkling2.py` of Miner Llama's v5 engine (`pascal-p106-v5`,
  upstream b12674 merged), in a `python:3.12-slim-bookworm` container with PyTorch 2.11.0 (CPU build), transformers
  4.57.6, numpy 2.2, sentencepiece, protobuf and tiktoken.
- **Quantizer:** `llama-quantize` of the v5 engine at `2d839da1d` (the build that will run the file), 8 threads, the
  cards hidden.
- The GGUF files are not in this repository (over 1 MB); they are made again by the command below.

## How it ran

One detached run on the build machine, 2026-11-28 20:48:23 to 21:12:30 UTC: the 20.2 GB download and its checksums
in 208 s (to 20:51:51), the packages, the conversion 20:52:23–20:59:15, Q8_0 20:59:16–21:07:46 (496.6 s), then the
files' checksums.

```bash
WORK=<folder on a bulk disk> LLAMA=<Miner Llama checkout at pascal-p106-v5, b12674 or later> \
QUANTIZE=<that engine's llama-quantize> bash run/make_files.sh
python3 -I run/tensor_types.py "$WORK/logs/quantize.log" > tensor_types.tsv
```

| File | What |
|---|---|
| [run/make_files.sh](run/make_files.sh) | the download at a fixed commit with its checksums, the converter's packages, the BF16 conversion and the Q8_0 quantization, each step resumable |
| [run/tensor_types.py](run/tensor_types.py) | counts a `llama-quantize` log's tensors by type |
| [tensor_types.tsv](tensor_types.tsv) | the Q8_0 file's tensors by type, MiB before and after |
