#!/usr/bin/env python3
"""C1222: tables from builds.sh's logs and v100_check.sh's outputs, the base against the candidate.

Usage: python3 -I tables.py <logs dir: base.log, cand.log> <check dir: archs/, tbo/> <out dir>

Writes:
  archs_compare.tsv   test-llama-archs, base against candidate (and the chunk arms against the base's qwen35 rows):
                      rows in each, rows the same, rows that differ, rows in one only, the models that differ
  archs_diff.txt      the rows that differ, both versions
  archs-<run>-1.txt   each run's table, colour codes removed
  tbo_compare.tsv     test-backend-ops per arm: results, passed, not supported, failed in each build; cases whose
                      pass flag differs between the builds
  tbo_failed.txt      every failed case per build and arm, with the test's own message
  warnings.tsv        each distinct compiler warning (file and message, line numbers dropped: the merges move lines)
                      and how often it appears in each build's log
"""
import collections
import os
import re
import sys

ANSI = re.compile(r'\x1b\[[0-9;]*m')
# a failed case's "[OP] ERR = ..." line has no newline, so its INSERT follows on the same line: search, not match
SQL = re.compile(r"INSERT INTO test_backend_ops \((.*?)\) VALUES \((.*)\);$")


# a source path as the tree names it ("/<anywhere>/src/ggml/src/x.cpp" -> "ggml/src/x.cpp"): the build folder stays out
TREE = re.compile(r'/[^\s:()]*/(?=ggml/(?:src|include)/|src/llama|src/models/|tests/|common/|tools/)')


def tree_path(text):
    return TREE.sub('', text) if '/' in text else text


def read(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        return [tree_path(ANSI.sub('', l.rstrip('\n'))) for l in f]


def archs_rows(lines):
    """test-llama-archs result rows keyed by (model, device, config), in order (as C1211's tables.py)"""
    rows = {}
    for l in lines:
        m = re.match(r'^arch (\S+) rc=(-?\d+)$', l)
        if m:
            rows[(m.group(1), 'process', 'exit code')] = m.group(2)
            continue
        f = [x.strip() for x in l.split('|')]
        if len(f) < 5 or f[0] != '' or f[1] in ('Model arch.', '') or set(f[1]) <= set('-'):
            continue
        rows[(f[1], f[2], f[3])] = ' | '.join(f[4:-1] if f[-1] == '' else f[4:])
    return rows


def archs_tables(check, out):
    d = os.path.join(check, 'archs')
    runs = {}
    for name in sorted(os.listdir(d)):
        m = re.match(r'(\w+)-1\.log$', name)
        if not m:
            continue
        lines = read(os.path.join(d, name))
        with open(os.path.join(out, f'archs-{m.group(1)}-1.txt'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(l for l in lines if l.startswith('|') or l.startswith('Summary') or l.startswith('arch ')
                               or 'GGML_ASSERT' in l) + '\n')
        runs[m.group(1)] = archs_rows(lines)
    pairs = [('base', 'cand', None), ('base', 'chunks', 'qwen35'), ('base', 'chunksasync', 'qwen35')]
    with open(os.path.join(out, 'archs_compare.tsv'), 'w', encoding='utf-8') as f, \
            open(os.path.join(out, 'archs_diff.txt'), 'w', encoding='utf-8') as g:
        f.write('run_a\trun_b\tmodels\trows_a\trows_b\tsame\tdiffer\tonly_a\tonly_b\tmodels_that_differ\n')
        for a, b, only in pairs:
            if a not in runs or b not in runs:
                continue
            ra = {k: v for k, v in runs[a].items() if only is None or k[0] == only}
            rb = runs[b]
            same = [k for k in ra if k in rb and ra[k] == rb[k]]
            differ = [k for k in ra if k in rb and ra[k] != rb[k]]
            only_a = [k for k in ra if k not in rb]
            only_b = [k for k in rb if k not in ra]
            models = sorted({k[0] for k in differ + only_a + only_b})
            f.write(f'{a}\t{b}\t{only or "all"}\t{len(ra)}\t{len(rb)}\t{len(same)}\t{len(differ)}\t{len(only_a)}\t'
                    f'{len(only_b)}\t{",".join(models) if models else "-"}\n')
            g.write(f'== {a} against {b} ({only or "every model"}) ==\n')
            for k in differ:
                g.write(f'{" | ".join(k)}\n  {a}: {ra[k]}\n  {b}: {rb[k]}\n')
            for k in only_a:
                g.write(f'{" | ".join(k)}\n  only in {a}: {ra[k]}\n')
            for k in only_b:
                g.write(f'{" | ".join(k)}\n  only in {b}: {rb[k]}\n')
            g.write('\n')


def sql_rows(path):
    rows = []
    for line in read(path):
        m = SQL.search(line.strip())
        if not m:
            continue
        fields = [x.strip() for x in m.group(1).split(',')]
        vals = m.group(2)[1:-1].split("', '")
        r = dict(zip(fields, vals))
        r['message'] = line.strip()[:m.start()].strip()  # "[OP] ERR = ..." of a failed case
        rows.append(r)
    return [r for r in rows if r.get('test_mode') == 'test']


def tbo_tables(check, out):
    d = os.path.join(check, 'tbo')
    with open(os.path.join(out, 'tbo_compare.tsv'), 'w', encoding='utf-8') as f, \
            open(os.path.join(out, 'tbo_failed.txt'), 'w', encoding='utf-8') as g:
        f.write('arm\tbuild\texit\tresults\tpassed\tnot_supported\tfailed\tcases_whose_pass_flag_differs\n')
        for arm in ('default', 'pascal'):
            per = {}
            for b in ('base', 'cand'):
                p = os.path.join(d, f'{b}-{arm}.sql')
                if not os.path.exists(p):
                    continue
                rows = sql_rows(p)
                ex = open(os.path.join(d, f'{b}-{arm}.exit')).read().strip()
                per[b] = (rows, ex)
            keyed = {b: collections.Counter((r['op_name'], r['op_params'], r['supported'], r['passed'])
                                            for r in rows) for b, (rows, _) in per.items()}
            diff = '-'
            if len(keyed) == 2:
                d1 = keyed['base'] - keyed['cand']
                d2 = keyed['cand'] - keyed['base']
                diff = str(len({k[:2] for k in d1} | {k[:2] for k in d2}))  # distinct (op, params)
            for b, (rows, ex) in per.items():
                sup = [r for r in rows if r['supported'] == '1']
                ok = [r for r in sup if r['passed'] == '1']
                g.write(f'== {b}, arm {arm} ==\n')
                for r in sup:
                    if r['passed'] != '1':
                        g.write(f"{r['op_name']}({r['op_params']}): {r['message'] or r['error_message']}\n")
                f.write(f'{arm}\t{b}\t{ex}\t{len(rows)}\t{len(ok)}\t{len(rows) - len(sup)}\t{len(sup) - len(ok)}\t{diff}\n')


WARN = re.compile(r'^(?P<file>[^ :(]+)(?:\((?P<l1>\d+)\)|:(?P<l2>\d+)(?::\d+)?)?:? *(?P<msg>warning.*)$')


def warnings(logs, out):
    counts = {}
    for b in ('base', 'cand'):
        c = collections.Counter()
        for l in read(os.path.join(logs, f'{b}.log')):
            if 'warning' not in l.lower():
                continue
            m = WARN.match(l)
            key = (m.group('file'), m.group('msg')) if m else ('', l.strip())
            c[key] += 1
        counts[b] = c
    keys = sorted(set(counts['base']) | set(counts['cand']))
    with open(os.path.join(out, 'warnings.tsv'), 'w', encoding='utf-8') as f:
        f.write('file\twarning\tbase\tcand\n')
        for k in keys:
            f.write(f'{k[0]}\t{k[1]}\t{counts["base"][k]}\t{counts["cand"][k]}\n')
        f.write(f'all\t(lines with "warning")\t{sum(counts["base"].values())}\t{sum(counts["cand"].values())}\n')


def main():
    logs, check, out = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    warnings(logs, out)
    archs_tables(check, out)
    tbo_tables(check, out)


if __name__ == '__main__':
    main()
