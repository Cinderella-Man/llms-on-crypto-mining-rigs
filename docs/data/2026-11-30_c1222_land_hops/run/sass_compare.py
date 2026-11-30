#!/usr/bin/env python3
"""C1222: compare two builds' card code kernel by kernel: the sm_61 SASS (what a P106 runs) and the compute-6.1 PTX
(what a newer card compiles) of one binary, from `cuobjdump -sass` and `cuobjdump -ptx` of each build.

Usage: python3 -I sass_compare.py <base.sass> <cand.sass> <base.ptx> <cand.ptx> > sass_compare.tsv

Each kernel's SASS is hashed without its addresses' comment columns (`/*0a50*/`) and the PTX per `.entry`/`.func`
body, so a kernel that only moved in the file counts as the same. Prints one row per kind (sass, ptx): kernels in each,
the same, differing, in one build only, and the names of the ones that differ or are new.
"""
import hashlib
import re
import sys


def sass_funcs(path):
    funcs, name, body = {}, None, []
    for line in open(path, encoding='utf-8', errors='replace'):
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            if name is not None:
                funcs[name] = hashlib.md5('\n'.join(body).encode()).hexdigest()
            name, body = m.group(1), []
            continue
        if re.match(r'\s*Fatbin ', line):
            # the next module's header: the last kernel of a module ends here, not at the next "Function"
            if name is not None:
                funcs[name] = hashlib.md5('\n'.join(body).encode()).hexdigest()
            name, body = None, []
            continue
        if name is not None:
            body.append(re.sub(r'/\*[0-9a-f]{4,}\*/', '', line).strip())
    if name is not None:
        funcs[name] = hashlib.md5('\n'.join(body).encode()).hexdigest()
    return funcs


def ptx_funcs(path):
    funcs, name, body, depth = {}, None, [], 0
    for line in open(path, encoding='utf-8', errors='replace'):
        if name is None:
            m = re.match(r'\s*(?:\.visible\s+|\.weak\s+)?\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)', line)
            if m:
                name, body, depth = m.group(1), [line.strip()], 0
                depth += line.count('{') - line.count('}')
            continue
        body.append(line.strip())
        depth += line.count('{') - line.count('}')
        if depth <= 0 and '}' in line:
            key = name
            n = 2
            while key in funcs:
                key = f'{name}#{n}'
                n += 1
            funcs[key] = hashlib.md5('\n'.join(body).encode()).hexdigest()
            name = None
    return funcs


def row(kind, a, b):
    same = [k for k in a if k in b and a[k] == b[k]]
    differ = sorted(k for k in a if k in b and a[k] != b[k])
    only_a = sorted(k for k in a if k not in b)
    only_b = sorted(k for k in b if k not in a)
    print(f'{kind}\t{len(a)}\t{len(b)}\t{len(same)}\t{len(differ)}\t{len(only_a)}\t{len(only_b)}\t'
          f'{",".join(differ) or "-"}\t{",".join(only_a) or "-"}\t{",".join(only_b) or "-"}')


print('kind\tkernels_base\tkernels_cand\tsame\tdiffer\tonly_base\tonly_cand\tdiffering\tbase_only\tcand_only')
row('sass_sm61', sass_funcs(sys.argv[1]), sass_funcs(sys.argv[2]))
row('ptx_compute61', ptx_funcs(sys.argv[3]), ptx_funcs(sys.argv[4]))
