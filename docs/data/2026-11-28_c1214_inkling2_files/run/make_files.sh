#!/usr/bin/env bash
# Inkling 2 Mini: the maker's checkpoint (thinkingmachines/Inkling-2-Mini, Apache 2.0) to our own GGUFs on a build
# machine's processor: the download with checksums, a BF16 GGUF (the quality reference) and a Q8_0 GGUF for the rig.
#   WORK=<folder on a bulk disk> LLAMA=<llama.cpp checkout whose converter reads inkling2_loop: b12611 or later>
#   QUANTIZE=<llama-quantize of the engine that will run the file> bash make_files.sh
# Each finished step leaves <step>.done in WORK, so a rerun skips it; the run ends with WORK/DONE or WORK/FAILED.
set -euo pipefail
: "${WORK:?}" "${LLAMA:?}" "${QUANTIZE:?}"
REPO=${REPO:-thinkingmachines/Inkling-2-Mini}
REV=${REV:-c9d028302cd0f035fdf8e7e91f089a4ce94d2195}   # the repository's commit of 2026-11-24, read 2026-11-28
IMAGE=${IMAGE:-python:3.12-slim-bookworm}
LABEL=${LABEL:-pascal-quants=1}
THREADS=${THREADS:-8}
HF=$WORK/hf; GG=$WORK/gguf; PYLIB=$WORK/pylib; PYTORCH=$WORK/pytorch; CONV=$WORK/conv; LOG=$WORK/logs
mkdir -p "$HF/tiktoken" "$GG" "$PYLIB" "$PYTORCH" "$CONV" "$LOG"
rm -f "$WORK/FAILED" "$WORK/DONE"
trap 'echo "FAILED at line $LINENO ($(date -u +%FT%TZ))" > "$WORK/FAILED"' ERR
stamp() { date -u +%FT%TZ; }

# 1. The maker's files at a fixed commit, checked against the SHA-256 the Hub lists for its large files.
if [ ! -f "$WORK/download.done" ]; then
  for f in README.md chat_template.jinja config.json generation_config.json hf_quant_config.json \
           model.safetensors.index.json processor_config.json special_tokens_map.json tokenizer_config.json \
           tokenizer.json tiktoken/tokenizer.model mtp.safetensors model-00001-of-00001.safetensors; do
    echo "$(stamp) download $f"
    wget -q -c --tries=30 --waitretry=15 -O "$HF/$f" "https://huggingface.co/$REPO/resolve/$REV/$f"
  done
  cat > "$WORK/SHA256SUMS.expected" <<'SUMS'
65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1  model-00001-of-00001.safetensors
7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2  mtp.safetensors
f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8  tiktoken/tokenizer.model
7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6  tokenizer.json
SUMS
  (cd "$HF" && sha256sum -c "$WORK/SHA256SUMS.expected") | tee "$LOG/sha256.txt"
  echo "$(stamp) download checked" && touch "$WORK/download.done"
fi

# 2. The converter's Python files, copied so the run does not depend on the checkout staying put.
if [ ! -f "$WORK/conv.done" ]; then
  cp -a "$LLAMA/convert_hf_to_gguf.py" "$LLAMA/conversion" "$LLAMA/gguf-py" "$CONV/"
  touch "$WORK/conv.done"
fi

# 3. The converter's packages (PyTorch's CPU build apart, so pip never pulls the CUDA wheels).
if [ ! -f "$WORK/pip.done" ]; then
  docker run --rm --label "$LABEL" --cpu-shares 256 -v "$WORK:$WORK" "$IMAGE" bash -euo pipefail -c "
    pip install -q --disable-pip-version-check --target '$PYTORCH' --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
    pip install -q --disable-pip-version-check --target '$PYLIB' 'numpy~=2.2.6' 'sentencepiece>=0.1.98,<0.3.0' \
      'transformers==4.57.6' 'protobuf>=4.21.0,<5.0.0' tiktoken 'tqdm>=4.27' 'pyyaml>=5.1' 'requests>=2.25'" \
    > "$LOG/pip.log" 2>&1
  touch "$WORK/pip.done"
fi

# 4. BF16 GGUF of the text model (the maker's NVFP4 and MXFP8 weights widened to BF16 exactly).
BF16=$GG/Inkling-2-Mini-BF16.gguf
if [ ! -f "$WORK/convert.done" ]; then
  echo "$(stamp) convert"
  docker run --rm --label "$LABEL" --cpu-shares 256 -e PYTHONPATH="$CONV/gguf-py:$PYLIB:$PYTORCH" \
    -v "$WORK:$WORK" "$IMAGE" nice -n 19 python "$CONV/convert_hf_to_gguf.py" --outtype bf16 --outfile "$BF16" "$HF" \
    > "$LOG/convert.log" 2>&1
  echo "$(stamp) converted" && touch "$WORK/convert.done"
fi

# 5. Q8_0 with the engine's own llama-quantize, on the processor only.
Q8=$GG/Inkling-2-Mini-Q8_0.gguf
if [ ! -f "$WORK/quantize.done" ]; then
  echo "$(stamp) quantize"
  CUDA_VISIBLE_DEVICES= nice -n 19 "$QUANTIZE" "$BF16" "$Q8" Q8_0 "$THREADS" > "$LOG/quantize.log" 2>&1
  echo "$(stamp) quantized" && touch "$WORK/quantize.done"
fi

# 6. Sizes and checksums of what was made.
(cd "$GG" && ls -l --time-style=+ *.gguf && md5sum *.gguf && sha256sum *.gguf) > "$WORK/RESULT.txt"
echo "$(stamp) done" && touch "$WORK/DONE"
