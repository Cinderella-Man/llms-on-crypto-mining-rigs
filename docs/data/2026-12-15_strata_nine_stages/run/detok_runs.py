#!/usr/bin/env python3
"""detok_runs.py VOCAB_JSON IDS_FILE RUN_DIR [RUN_DIR ...]: for each run's results.jsonl, the last 300 characters of each
prompt and the generated text (byte-level BPE from the pack's tokenizer/vocab.json), and whether the generated ids are
the same across the runs given (request by request)."""
import json, sys

def b2u():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

u2b = b2u()
inv = {v: k for k, v in json.load(open(sys.argv[1])).items()}
ids = [int(x) for x in open(sys.argv[2]).read().split(",") if x.strip()]
def text(toks):
    s = "".join(inv.get(t, f"<{t}>") for t in toks)
    return bytes(u2b.get(c, ord("?")) for c in s).decode("utf-8", "replace")

runs = {}
for d in sys.argv[3:]:
    runs[d] = [json.loads(l) for l in open(d + "/results.jsonl")]
first = sys.argv[3]
for i, r in enumerate(runs[first]):
    prompt = ids[r["offset"]:r["offset"] + r["size"]]
    print(f"=== request {i}: {r['size']} prompt tokens at offset {r['offset']}")
    print("--- prompt tail:\n" + text(prompt)[-300:])
    print(f"--- generated ({first.rsplit('/', 1)[-1]}):\n" + text(r["toks"]))
    for d, rs in runs.items():
        if d == first or i >= len(rs): continue
        a, b = r["toks"], rs[i]["toks"]
        same = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
        print(f"--- {d.rsplit('/', 1)[-1]}: {'identical' if a == b else f'first {same} of {len(a)} tokens identical'}")
    print()
