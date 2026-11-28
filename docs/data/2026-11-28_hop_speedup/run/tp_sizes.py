"""Sum a split GGUF's tensor bytes by how llama.cpp's tensor split (-sm tensor) places them: split across the cards, or
mirrored (a whole copy on every card). Pure Python: a tensor's size is the gap to the next tensor's offset.
Usage: tp_sizes.py <shard1> [<shard2> ...]"""
import os
import re
import struct
import sys
from collections import defaultdict

SPLIT = [r"blk\.\d*\.attn_q.weight", r"blk\.\d*\.attn_(k|v).weight", r"blk\.\d*\.attn_qkv.weight",
         r"blk\.\d*\.attn_qkv_gate.weight", r"blk\.\d*\.attn_output.weight", r"blk\.\d*\.attn_gate.weight",
         r"blk\.\d*\.ssm_alpha.weight", r"blk\.\d*\.ssm_beta.weight", r"blk\.\d*\.ssm_ba.weight",
         r"blk\.\d*\.ssm_beta_alpha.weight", r"blk\.\d*\.ssm_conv1d.weight", r"blk\.\d*\.ssm_out.weight",
         r"blk\.\d*\.ssm_dt.bias", r"blk\.\d*\.ssm_a",
         r"blk\.\d*\.ffn_up(_exps)?.weight", r"blk\.\d*\.ffn_gate(_exps)?.weight",
         r"blk\.\d*\.ffn_gate_up(_exps)?.weight", r"blk\.\d*\.ffn_down(_exps)?.weight", r"output\.weight",
         r"blk\.\d*\.attn_(q|k)_norm\.weight"]
SPLIT = [re.compile(p) for p in SPLIT]
SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def skip_val(f, t):
    if t == 8:
        rstr(f)
    elif t == 9:
        (et,), (n,) = rd(f, "I"), rd(f, "Q")
        if et in SIZES:
            f.seek(SIZES[et] * n, 1)
        else:
            for _ in range(n):
                skip_val(f, et)
    else:
        f.seek(SIZES[t], 1)


def tensors(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        (ver,), (nt,), (nkv,) = rd(f, "I"), rd(f, "Q"), rd(f, "Q")
        align = 32
        for _ in range(nkv):
            k = rstr(f)
            (t,) = rd(f, "I")
            if k == "general.alignment":
                (align,) = rd(f, "I")
            else:
                skip_val(f, t)
        infos = []
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, "I")
            rd(f, "Q" * nd)
            (typ,), (off,) = rd(f, "I"), rd(f, "Q")
            infos.append((off, name))
        start = (f.tell() + align - 1) // align * align
    end = os.path.getsize(path) - start
    infos.sort()
    for i, (off, name) in enumerate(infos):
        nxt = infos[i + 1][0] if i + 1 < len(infos) else end
        yield name, nxt - off


by = defaultdict(lambda: [0, 0])
tot = defaultdict(int)
for path in sys.argv[1:]:
    for name, nb in tensors(path):
        kind = "split" if any(p.fullmatch(name) for p in SPLIT) else "mirrored"
        key = re.sub(r"^blk\.\d+\.", "blk.N.", name)
        by[(kind, key)][0] += 1
        by[(kind, key)][1] += nb
        tot[kind] += nb
for kind in ("split", "mirrored"):
    print(f"{kind}: {tot[kind] / 2**20:.1f} MiB")
    for (k, key), (n, nb) in sorted(by.items(), key=lambda x: -x[1][1]):
        if k == kind and nb >= 2**20:
            print(f"  {key}: {n} tensors, {nb / 2**20:.1f} MiB")
