#!/usr/bin/env python3
"""tokens_check.py: do llama-perplexity logit files read the same tokens? (C1180)

    python3 -I tokens_check.py <reference .kld> <other .kld> [...]

A file written by `llama-perplexity --kl-divergence-base` starts with "_logits_", then n_ctx (uint32), n_vocab and
n_chunk (int32), then the n_ctx * n_chunk evaluated tokens (int32), chunk after chunk: the text's first n_ctx * n_chunk
tokens. For each other file this prints its header and whether its tokens equal the reference's first ones (a file of
one 65,536-token chunk against twelve of 8,192: the first 65,536). Reads only the headers and the token arrays.
"""
import struct
import sys


def head(path):
    with open(path, "rb") as f:
        magic = f.read(8)
        n_ctx, n_vocab, n_chunk = struct.unpack("<Iii", f.read(12))
        toks = f.read(4 * n_ctx * n_chunk)
    return magic, n_ctx, n_vocab, n_chunk, toks


def main():
    ref = head(sys.argv[1])
    print(f"reference {sys.argv[1]}: magic {ref[0]!r}, n_ctx {ref[1]}, n_vocab {ref[2]}, n_chunk {ref[3]}")
    bad = 0
    for p in sys.argv[2:]:
        h = head(p)
        n = len(h[4])
        same = h[2] == ref[2] and n <= len(ref[4]) and h[4] == ref[4][:n]
        first_diff = None
        if not same and h[2] == ref[2]:
            m = min(n, len(ref[4])) // 4
            a = struct.unpack(f"<{m}i", h[4][:4 * m])
            b = struct.unpack(f"<{m}i", ref[4][:4 * m])
            first_diff = next((i for i in range(m) if a[i] != b[i]), None)
        print(f"{p}: magic {h[0]!r}, n_ctx {h[1]}, n_vocab {h[2]}, n_chunk {h[3]}, {n // 4} tokens: "
              f"{'the same tokens as the reference' if same else f'DIFFERENT (first at token {first_diff})'}")
        bad += not same
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
