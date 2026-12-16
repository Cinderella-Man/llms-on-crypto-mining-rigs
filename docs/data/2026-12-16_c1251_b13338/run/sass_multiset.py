#!/usr/bin/env python3
"""C1250: kernels compared as sets of listings, whatever their copy number (standard library only).

A kernel name can have several copies in one program, one per translation unit that instantiates it (the IQ2 types'
MMQ kernels in their own unit and in the PRMT units the landing adds). sass_compare.py pairs copies by their order in
the file, so a new unit shifts the pairing. Here every copy of each name matching a pattern is normalised as
sass_norm.py's nolabel form (addresses and encodings dropped, label numbers renumbered within the kernel) and the base's
listings are looked for in the head's, as a multiset. With --diff, each named kernel's first copy is shown as a unified
diff of the normalised forms (for kernels whose listings differ in length).

Usage: python3 -I sass_multiset.py <base.sass> <head.sass> <name regex> [<name regex> ...] [--diff]
"""
import collections
import difflib
import re
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from sass_norm import nolabel  # noqa: E402

args = [a for a in sys.argv[3:] if a != "--diff"]
show = "--diff" in sys.argv
pats = [re.compile(p) for p in args]


def listings(path):
    out, name, buf = collections.defaultdict(list), None, []
    def flush():
        if name is not None and any(p.search(name) for p in pats):
            out[name].append(nolabel(buf))
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"\s*Function : (\S+)", line)
            if m:
                flush()
                name, buf = m.group(1), []
            elif name is not None:
                buf.append(line.rstrip("\n"))
    flush()
    return out


b, h = listings(sys.argv[1]), listings(sys.argv[2])
for name in sorted(set(b) | set(h)):
    hb = collections.Counter("\n".join(x) for x in h.get(name, []))
    found = 0
    for x in b.get(name, []):
        k = "\n".join(x)
        if hb[k] > 0:
            hb[k] -= 1
            found += 1
    print(f"{name[:110]}: base copies {len(b.get(name, []))}, head copies {len(h.get(name, []))}, "
          f"base copies found in the head {found}, head copies without a base twin {sum(hb.values())}")
    if show and b.get(name) and h.get(name) and found < len(b[name]):
        for l in list(difflib.unified_diff(b[name][0], h[name][0], "base", "head", n=1, lineterm=""))[:60]:
            print("    " + l)
