#!/usr/bin/env python3
# C308 (Q868): the GPU tables of docs/data/2026-12-15_c308_gdn_floor/gpu from run.sh's work folders.
#   python3 -I tables.py <run.sh's W> <the snapshot cases' W> <out folder>
# Reads checks/tbo/*.log, greedy/*/, greedy/compare.txt, greedy/probs/compare.txt, logits/, count/by_kernel.tsv and
# logs/run-*.out (the count step's totals) under W, and
# checks/tbo/*.log under the second folder (GATED_DELTA_NET_SNAP, built at the branch's third commit).
import csv
import json
import os
import re
import sys

W, WS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
ANSI = re.compile(r'\x1b\[[0-9;]*m')
CASE = re.compile(r'^\s*(?:\[[^\]]*\] ERR = \S+ > \S+\s+)*((?:GATED_DELTA_NET|GDN_AB)\w*\([^)]*\)):?\s*(OK|FAIL|not supported.*)?')
ARMS = {
    'unset': '',
    'floor': 'GGML_CUDA_GDN_FLOOR=2',
    'floor-cg1': 'GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_FLOOR_CG=1',
    'floor-cg4': 'GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_FLOOR_CG=4',
    'ab': 'GGML_CUDA_GDN_AB=2',
    'both': 'GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_AB=2',
    'floor-fault': 'GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_FLOOR_FAULT=1',
    'ab-fault': 'GGML_CUDA_GDN_AB=2 GGML_CUDA_GDN_AB_FAULT=1',
}


def cases(path):
    """case -> OK, FAIL or not supported, from a test-backend-ops log (a failing case's line starts with its ERRs)"""
    out = {}
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            line = ANSI.sub('', line.rstrip('\n'))
            m = CASE.match(line)
            if not m or not m.group(2):
                continue
            st = m.group(2)
            out[m.group(1)] = 'not supported' if st.startswith('not supported') else st
    return out


def summary_line(path):
    with open(path, encoding='utf-8', errors='replace') as f:
        for line in f:
            m = re.search(r'(\d+)/(\d+) tests passed', ANSI.sub('', line))
            if m:
                return int(m.group(1)), int(m.group(2))
    return None, None


# test-backend-ops: per arm, and per case
rows, per_case = [], {}
for build, base in (('c29b65366', W), ('ba3aada60', WS)):
    d = os.path.join(base, 'checks', 'tbo')
    if not os.path.isdir(d):
        continue
    for arm in ARMS:
        p = os.path.join(d, arm + '.log')
        if not os.path.exists(p):
            continue
        c = cases(p)
        passed, total = summary_line(p)
        ops = sorted({k.split('(')[0] for k in c})
        rows.append([build, arm, ARMS[arm], ','.join(ops), passed, total,
                     sum(1 for v in c.values() if v == 'FAIL'), sum(1 for v in c.values() if v == 'not supported')])
        for k, v in c.items():
            per_case.setdefault((build, k), {})[arm] = v
with open(os.path.join(OUT, 'backend_ops_summary.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['build', 'arm', 'switches', 'ops', 'passed', 'cases_run', 'failed', 'not_supported_on_the_card'])
    w.writerows(rows)
arms = list(ARMS)
with open(os.path.join(OUT, 'backend_ops_cases.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['build', 'case'] + arms)
    for (build, k), v in sorted(per_case.items()):
        w.writerow([build, k] + [v.get(a, '') for a in arms])

# greedy replies and memory after the load
with open(os.path.join(OUT, 'greedy_replies.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['prompt', 'arm_a', 'arm_b', 'result'])
    for line in open(os.path.join(W, 'greedy', 'compare.txt'), encoding='utf-8'):
        m = re.match(r'^(code|prose) (\S+-rs\d)-(\S+-rs\d): (.*)$', line.strip())
        if m:
            w.writerow([m.group(1), m.group(2), m.group(3), m.group(4)])
    pc = os.path.join(W, 'greedy', 'probs', 'compare.txt')
    if os.path.exists(pc):
        for line in open(pc, encoding='utf-8'):
            p, _, r = line.strip().partition(': ')
            w.writerow([p, 'unset-rs0 (top-5 probabilities)', 'both-rs0 (top-5 probabilities)', r])
with open(os.path.join(OUT, 'greedy_memory.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['arm', 'LLAMA_RS_REPLAY', 'card', 'MiB_used_after_load', 'MiB_total'])
    for arm in sorted(os.listdir(os.path.join(W, 'greedy'))):
        p = os.path.join(W, 'greedy', arm, 'mem.csv')
        if not os.path.exists(p):
            continue
        for line in open(p):
            card, used, tot = [x.strip() for x in line.split(',')]
            w.writerow([arm.rsplit('-rs', 1)[0], arm.rsplit('-rs', 1)[1], card, used, tot])

# logits: the files compared, the KLD of both against unset
KEYS = ('Mean    KLD', 'Maximum KLD', '99.9%   KLD', 'Median  KLD', 'RMS Δp', 'Same top p', 'Mean PPL(Q)/PPL(base)')
with open(os.path.join(OUT, 'logits.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['ubatch', 'logits_files'] + [k.replace('  ', ' ').replace('  ', ' ') for k in KEYS])
    cmp = {}
    for line in open(os.path.join(W, 'logits', 'cmp.txt'), encoding='utf-8'):
        m = re.match(r'^ub (\d+): (.*)$', line.strip())
        if m:
            cmp[m.group(1)] = m.group(2)
    for ub in sorted(cmp):
        vals = {}
        for line in open(os.path.join(W, 'logits', f'both-vs-unset-ub{ub}.log'), encoding='utf-8', errors='replace'):
            for k in KEYS:
                if line.startswith(k):
                    vals[k] = line.split(':', 1)[1].strip()
        w.writerow([ub, cmp[ub]] + [vals.get(k, '') for k in KEYS])

# launches
with open(os.path.join(OUT, 'launches.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['arm', 'llama-bench tg 8', 'tg 16', 'kernels per decoded token', 'pp 4, twice', 'pp 4, four times',
                'kernels per 4-token pass'])
    n = {}
    logs = os.path.join(W, 'logs')
    for fn in sorted(os.listdir(logs)):
        if fn.startswith('run-') and fn.endswith('.out'):
            for line in open(os.path.join(logs, fn), encoding='utf-8', errors='replace'):
                m = re.match(r'^(unset|both) (tg8|tg16|pp4x2|pp4x4): (\d+) kernels', line)
                if m:
                    n[(m.group(1), m.group(2))] = int(m.group(3))
    for arm in ('unset', 'both'):
        c = {k: n[(arm, k)] for k in ('tg8', 'tg16', 'pp4x2', 'pp4x4')}
        w.writerow([arm, c['tg8'], c['tg16'], (c['tg16'] - c['tg8']) / 8, c['pp4x2'], c['pp4x4'],
                    (c['pp4x4'] - c['pp4x2']) / 2])
by = {}
for line in open(os.path.join(W, 'count', 'by_kernel.tsv'), encoding='utf-8'):
    arm, what, n, name = line.rstrip('\n').split('\t', 3)
    by.setdefault((what, name), {})[arm] = float(n)
with open(os.path.join(OUT, 'launches_changed_kernels.tsv'), 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t', lineterminator='\n')
    w.writerow(['per', 'kernel', 'unset', 'both', 'change'])
    for (what, name), v in sorted(by.items()):
        u, b = v.get('unset', 0.0), v.get('both', 0.0)
        if u != b:
            w.writerow([what, re.sub(r'\(const .*$', '', name), f'{u:.2f}', f'{b:.2f}', f'{b - u:+.2f}'])
print('tables written to', OUT)
