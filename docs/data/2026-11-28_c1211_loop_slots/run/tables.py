#!/usr/bin/env python3
"""C1211: tables from run.sh's outputs.

Usage: python3 -I tables.py <work dir W> <out dir>

Reads W/loop/<build>-<shape>.log (test-llama-archs --loop-slots) and W/archs/<run>-<cards>.log (test-llama-archs over
every model) and writes:
  loop_slots.tsv         one row per load: build, fixture shape, model, devices, LLAMA_LOOP_SLOTS, graph splits,
                         copies into the splits and card changes of a one-token decode, the logits' verdict
  loop_slots_splits.txt  each load's placement line and its one-token decode's splits (backend, copies, their names)
  archs_compare.tsv      per pair of test-llama-archs runs: rows in each, rows the same, rows that differ, rows in one only
  archs_diff.txt         the rows that differ, both versions
  archs-<run>-<cards>.txt each run's table, colour codes removed
"""
import os
import re
import sys

ANSI = re.compile(r'\x1b\[[0-9;]*m')


def clean(line):
    return ANSI.sub('', line.rstrip('\n'))


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return [clean(l) for l in f]


def loop_tables(w, out):
    rows = []
    details = []
    d = os.path.join(w, 'loop')
    if not os.path.isdir(d):
        return
    for name in sorted(os.listdir(d)):
        m = re.match(r'(\w+)-(\w+)\.log$', name)
        if not m:
            continue
        build, shape = m.groups()
        lines = read(os.path.join(d, name))
        in_details = False
        for l in lines:
            if l.startswith("The one-token decode's splits"):
                in_details = True
                details.append(f'== {build}, fixture {shape} ==')
                continue
            if in_details:
                if l.startswith('Summary'):
                    in_details = False
                    details.append(l)
                    details.append('')
                else:
                    details.append(l)
                continue
            f = [x.strip() for x in l.split('|')]
            if len(f) >= 8 and f[0] == '' and f[4].isdigit():
                rows.append([build, shape, f[1], f[2], f[3], f[4], f[5], f[6], f[7]])
    with open(os.path.join(out, 'loop_slots.tsv'), 'w', encoding='utf-8') as f:
        f.write('build\tfixture\tmodel\tdevices\tLLAMA_LOOP_SLOTS\tsplits\tcopies\tcard_changes\tlogits_vs_first_gpu_alone\n')
        for r in rows:
            f.write('\t'.join(r) + '\n')
    with open(os.path.join(out, 'loop_slots_splits.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(details) + '\n')


def archs_rows(lines):
    """test-llama-archs result rows keyed by (model, device, config), in order"""
    rows = {}
    for l in lines:
        m = re.match(r'^arch (\S+) rc=(-?\d+)$', l)
        if m:
            rows[(m.group(1), 'process', 'exit code')] = m.group(2)
            continue
        f = [x.strip() for x in l.split('|')]
        if len(f) < 5 or f[0] != '' or f[1] in ('Model arch.', '') or set(f[1]) <= set('-'):
            continue
        # a configuration that aborts leaves its row with the abort message in place of its results
        key = (f[1], f[2], f[3])
        rows[key] = ' | '.join(f[4:-1] if f[-1] == '' else f[4:])
    return rows


def archs_tables(w, out):
    d = os.path.join(w, 'archs')
    if not os.path.isdir(d):
        return
    runs = {}
    for name in sorted(os.listdir(d)):
        m = re.match(r'(\w+)-(\d+)\.log$', name)
        if not m:
            continue
        lines = read(os.path.join(d, name))
        with open(os.path.join(out, f'archs-{m.group(1)}-{m.group(2)}.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(l for l in lines if l.startswith('|') or l.startswith('Summary') or l.startswith('arch ')
                               or 'GGML_ASSERT' in l) + '\n')
        runs[(m.group(1), m.group(2))] = archs_rows(lines)
    pairs = [(('base', '1'), ('branch', '1')), (('base', '3'), ('branch', '3')), (('base', '3'), ('branch0', '3'))]
    with open(os.path.join(out, 'archs_compare.tsv'), 'w', encoding='utf-8') as f, \
            open(os.path.join(out, 'archs_diff.txt'), 'w', encoding='utf-8') as g:
        f.write('cards\trun_a\trun_b\trows_a\trows_b\tsame\tdiffer\tonly_a\tonly_b\tmodels_that_differ\n')
        for a, b in pairs:
            if a not in runs or b not in runs:
                continue
            ra, rb = runs[a], runs[b]
            same = [k for k in ra if k in rb and ra[k] == rb[k]]
            differ = [k for k in ra if k in rb and ra[k] != rb[k]]
            only_a = [k for k in ra if k not in rb]
            only_b = [k for k in rb if k not in ra]
            models = sorted({k[0] for k in differ + only_a + only_b})
            f.write(f'{a[1]}\t{a[0]}\t{b[0]}\t{len(ra)}\t{len(rb)}\t{len(same)}\t{len(differ)}\t{len(only_a)}\t{len(only_b)}\t'
                    f'{",".join(models) if models else "-"}\n')
            g.write(f'== {a[0]} against {b[0]}, {a[1]} card(s) ==\n')
            for k in differ:
                g.write(f'{" | ".join(k)}\n  {a[0]}: {ra[k]}\n  {b[0]}: {rb[k]}\n')
            for k in only_a:
                g.write(f'{" | ".join(k)}\n  only in {a[0]}: {ra[k]}\n')
            for k in only_b:
                g.write(f'{" | ".join(k)}\n  only in {b[0]}: {rb[k]}\n')
            g.write('\n')


def main():
    w, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    loop_tables(w, out)
    archs_tables(w, out)


if __name__ == '__main__':
    main()
