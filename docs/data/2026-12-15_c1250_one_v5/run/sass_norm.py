#!/usr/bin/env python3
"""C1250: the kernels that sass_compare.py found differing, compared again without what the kernel's own code does not
decide (standard library only).

cuobjdump -sass prints each instruction with its address and its encoding, and names branch targets .L_x_<n> with n
counted over the whole file, so a kernel whose instructions are the same can print other label numbers when kernels
are added before it in the cubin. This script reads two listings, takes each kernel named in the differing list
(sass_compare.py's sass_compare_differing.tsv: mangled name, copy), and compares it in three forms:
  raw      the listing as printed
  nolabel  addresses and encodings dropped, each .L_x_<n> renumbered in the order it first appears in the kernel, and
           only instructions, labels and the header flags kept (not the fatbin headers printed after a section's last
           kernel)
  noconst  as nolabel, and every constant-bank address c[0x<bank>][0x<offset>] of a bank other than 0 (the kernel's
           parameters) masked: banks 3 and up hold the module's global constants and data addresses, which move when
           the translation unit gains other kernels' data
Writes <out.tsv>: kernel, copy, instructions (base, head), differing lines in each form, and the first differing line
of the last form.

Usage: python3 -I sass_norm.py <base.sass> <head.sass> <differing.tsv> <out.tsv>
"""
import collections
import re
import sys

ADDR = re.compile(r"/\*[0-9a-f]{4,}\*/")
ENC = re.compile(r"/\* 0x[0-9a-f]+ \*/")
LABEL = re.compile(r"\.L_x_\d+")
CONST = re.compile(r"c\[0x([0-9a-f]+)\]\[0x[0-9a-f]+\]")


def kernels(path, want):
    out, name, buf, seen = {}, None, [], collections.Counter()
    def flush():
        if name is not None:
            seen[name] += 1
            if (name, seen[name]) in want:
                out[(name, seen[name])] = buf[:]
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


def nolabel(ls):
    # instructions, label lines and the kernel's header flags only: the fatbin headers that cuobjdump prints between
    # two code sections land under whichever kernel ends a section, which moves when a unit gains kernels
    out, labels = [], {}
    for l in ls:
        l = ENC.sub("", ADDR.sub("", l)).strip()
        if not (";" in l or re.match(r"\.L_x_\d+:", l) or "headerflags" in l):
            continue
        l = LABEL.sub(lambda m: labels.setdefault(m.group(0), f".L{len(labels)}"), l)
        out.append(l)
    return out


def noconst(ls):
    return [CONST.sub(lambda m: m.group(0) if m.group(1) == "0" else f"c[0x{m.group(1)}][*]", l) for l in nolabel(ls)]


def ndiff(a, b):
    return sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))


def main():
    want = set()
    for l in open(sys.argv[3], encoding="utf-8"):
        c = l.rstrip("\n").split("\t")
        if len(c) >= 2 and c[1].isdigit():
            want.add((c[0], int(c[1])))
    b, h = kernels(sys.argv[1], want), kernels(sys.argv[2], want)
    rows = []
    for k in sorted(want):
        if k not in b or k not in h:
            continue
        raw = ndiff(b[k], h[k])
        nl = ndiff(nolabel(b[k]), nolabel(h[k]))
        nb, nh = noconst(b[k]), noconst(h[k])
        nc = ndiff(nb, nh)
        first = next((f"{x} / {y}" for x, y in zip(nb, nh) if x != y), "-" if nc == 0 else "length")
        def ins(ls): return sum(1 for l in ls if ADDR.search(l))
        rows.append([k[0], str(k[1]), str(ins(b[k])), str(ins(h[k])), str(raw), str(nl), str(nc), first[:240]])
    with open(sys.argv[4], "w", encoding="utf-8") as f:
        f.write("kernel\tcopy\tinstructions base\tinstructions head\tlines differing raw\twithout addresses and label numbers"
                "\tand without global constant addresses\tfirst differing line (base / head)\n")
        for r in rows:
            f.write("\t".join(r) + "\n")
    tot = collections.Counter()
    for r in rows:
        tot["kernels"] += 1
        tot["same without label numbers"] += r[5] == "0"
        tot["same without label numbers and global constant addresses"] += r[6] == "0"
    print("; ".join(f"{k} {v}" for k, v in tot.items()))
    for r in rows:
        if r[6] != "0":
            print("\t".join(r[:7]) + "\t" + r[7][:160])


if __name__ == "__main__":
    main()
