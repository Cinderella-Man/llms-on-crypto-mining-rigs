#!/usr/bin/env python3
"""C1189: the static machine code of the IQ2 MMQ kernels, upstream's tile loader against the PRMT one.

    python3 -I sass_count.py OLD.sass NEW.sass TYPE > table.tsv

OLD.sass and NEW.sass: `cuobjdump -sass` of template-instances/mmq-instance-<type>.cu.o and of
mmq-instance-iq2prmt-<type>.cu.o from the same build. Both hold the same kernels under the same names (the PRMT copies
have internal linkage in their own object), so they pair by name. For every mul_mat_q kernel present in both: its tile
width J and row check (from the name), the instruction count of each, the count of PRMT, XMAD (Pascal's 16-bit
multiply-add; a 32-bit multiply is three) and IMAD, and the decodes of 8 weights the PRMT copy holds (each takes four
PRMT: the sign table, the reorder and two value reads). "per 8 weights" is the instruction difference divided by those
decodes: the loader's saving per 8-weight group of one thread, as compiled (static code, not a timing).
"""
import collections
import re
import sys

INSN = re.compile(r'/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_]*)(?:\.[A-Z0-9_.]+)?\b')
# _ZL9mul_mat_qIL9ggml_type16ELi64ELb0EL9ggml_prec0ELb0ELb0ELb0EEv...: type, J, fallback, prec, has_fusion, kq_fp32, force_tiling
NAME = re.compile(r'mul_mat_qIL9ggml_type(\d+)ELi(\d+)ELb([01])EL9ggml_prec(\d+)ELb([01])ELb([01])ELb([01])E')


def kernels(path):
    out, arch, name = {}, '', None
    for line in open(path, errors='replace'):
        m = re.match(r'\s*arch = (\S+)', line)
        if m:
            arch = m.group(1)
            continue
        m = re.match(r'\s*Function : (\S+)', line)
        if m:
            name = m.group(1)
            out[(arch, name)] = collections.Counter()
            continue
        if name is None:
            continue
        m = INSN.search(line)
        if m:
            c = out[(arch, name)]
            c['total'] += 1
            c[m.group(1)] += 1
    return out


def main():
    old, new, typ = kernels(sys.argv[1]), kernels(sys.argv[2]), sys.argv[3]
    print('type\tarch\tJ\trow_check\tforce_tiling\tinsns_old\tinsns_prmt\tdiff\tprmt_old\tprmt_new\txmad_old\txmad_new'
          '\timad_old\timad_new\tdecodes\tper_8_weights')
    rows = []
    for key in sorted(set(old) & set(new)):
        arch, name = key
        m = NAME.search(name)
        if not m or m.group(5) != '0':
            continue
        o, n = old[key], new[key]
        if o['total'] < 64:  # NO_DEVICE_CODE stubs of tile shapes the tables leave out
            continue
        decodes = (n['PRMT'] - o['PRMT']) / 4
        diff = o['total'] - n['total']
        per8 = f'{diff / decodes:.2f}' if decodes > 0 else ''
        rows.append((typ, arch, int(m.group(2)), m.group(3), m.group(7), o['total'], n['total'], diff, o['PRMT'], n['PRMT'],
                     o['XMAD'], n['XMAD'], o['IMAD'], n['IMAD'], f'{decodes:g}', per8))
    for r in sorted(rows, key=lambda r: (r[1], r[2], r[3], r[4])):
        print('\t'.join(map(str, r)))
    only = sorted(k[1] for k in set(old) ^ set(new) if NAME.search(k[1]))
    if only:
        print(f'# kernels in one object only: {len(only)}', file=sys.stderr)


if __name__ == '__main__':
    main()
