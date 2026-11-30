#!/usr/bin/env python3
"""Print a GGUF file's metadata and tensor list from its header only (no numpy, no tensor data read).

Output, tab-separated: `kv <key> <value>` for every key (arrays of more than 64 values as `array[<n>]`, the
tokenizer's lists skipped), then `tensor <name> <type> <ne0>x<ne1>x... ` per tensor. Type names are Miner Llama's
ggml types (upstream's plus Q2_0, N2P and the other fork types), so it reads Swift's and Miner Llama's files too.

Usage: python3 -I gguf_header.py <file.gguf> [<file.gguf> ...]
"""
import struct
import sys

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1", 10: "Q2_K",
         11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
         19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32",
         27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
         41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3", 500: "N2P", 501: "N3P", 502: "N2P_128", 503: "N3P_128",
         504: "Q4_1_64"}
# GGUF value types: fixed sizes and struct codes
FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def rd(f, fmt):
    return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))


def rstr(f):
    (n,) = rd(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def rval(f, t):
    if t == 8:
        return rstr(f)
    if t == 9:
        (at,) = rd(f, "I")
        (n,) = rd(f, "Q")
        if at in FMT and n > 64:
            f.seek(struct.calcsize("<" + FMT[at]) * n, 1)
            return f"array[{n}]"
        vals = [rval(f, at) for _ in range(n)]
        return f"array[{n}]" if n > 64 else vals
    return rd(f, FMT[t])[0]


for path in sys.argv[1:]:
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", path
        rd(f, "I")
        nt, nkv = rd(f, "QQ")
        print(f"file\t{path.rsplit('/', 1)[-1]}")
        for _ in range(nkv):
            key = rstr(f)
            (t,) = rd(f, "I")
            v = rval(f, t)
            if not key.startswith("tokenizer.ggml."):
                print(f"kv\t{key}\t{v}")
        for _ in range(nt):
            name = rstr(f)
            (nd,) = rd(f, "I")
            dims = rd(f, "Q" * nd)
            (t,) = rd(f, "I")
            rd(f, "Q")
            print(f"tensor\t{name}\t{TYPES.get(t, t)}\t{'x'.join(map(str, dims))}")
