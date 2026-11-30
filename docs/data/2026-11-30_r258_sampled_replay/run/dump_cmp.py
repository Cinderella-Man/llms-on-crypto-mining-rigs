#!/usr/bin/env python3
"""dump_cmp.py: compare the verify steps of two loads (or of requests within one load) from llama-server's
LLAMA_SPEC_DUMP files (R258, Q1937).

A dump line is one verify step: "run" (the server's start, so loads appended to one file are told apart), "task",
"pos" (the position of "last"), "n_prompt", "temp", "last", "draft" (the drafted tokens), "sampled" (the tokens taken:
the accepted drafts and then the target's own), "cand"/"p" (the draft's candidates and their probabilities per drafted
position), "pick", "tgt_ids"/"tgt_p" (the target's 8 most probable tokens and their probabilities at temperature 1,
rounded to 1e-5, per output row) and "tgt_ps" (the probability of the token taken, per row).

  dump_cmp.py A B            pairs the k-th request of load A with the k-th of load B
  dump_cmp.py A --within 5,8 pairs request 5 of load A with request 8 of load A (each listed one with the first)

A and B are FILE or FILE@N, N the N-th server start in FILE (0 by default). Requests are counted from 0 in the order
their first step appears; --labels requests.csv names them by the load's rows that drafted (draft_n > 0).

For each pair of requests: the steps that pair up (the same pos, last token and draft), the first position where the
two replies differ (from the steps' tokens), the first paired step whose numbers differ (the draft's candidates and
probabilities as a set, the target's ids and probabilities, the taken token's probability) and the first paired step
whose tokens differ. A paired step is compared only while both replies are equal up to its position, so both read the
same text. "Order" counts paired steps whose numbers are equal and whose draft candidates come in another order.
Ties: per load, the output rows where two of the target's 8 probabilities are equal (to 1e-5), those where the token
taken is one of an equal pair, and the drafted positions where two of the draft's candidates' probabilities are equal.
"""
import argparse
import csv
import json
import sys
from collections import OrderedDict

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('a', help='FILE or FILE@N')
ap.add_argument('b', nargs='?', help='FILE or FILE@N (not with --within)')
ap.add_argument('--within', help='request numbers in load A, comma-separated: each paired with the first')
ap.add_argument('--labels', nargs='*', default=[], metavar='CSV:LOAD',
                help="requests.csv and the load's name for A (and B), to name the requests")
ap.add_argument('--tsv', help='one line per pair of requests to this file')
ap.add_argument('--show', type=int, default=1, help='print the first N differing steps of each pair in full (1)')
A = ap.parse_args()


def load(spec):
    path, _, n = spec.partition('@')
    n = int(n or 0)
    runs = OrderedDict()
    with open(path) as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                sys.exit(f'{path}:{i + 1}: not JSON')
            runs.setdefault(d['run'], []).append(d)
    if n >= len(runs):
        sys.exit(f'{path}: {len(runs)} server start(s), no @{n}')
    steps = list(runs.values())[n]
    tasks = OrderedDict()
    for d in steps:
        tasks.setdefault(d['task'], []).append(d)
    return list(tasks.values()), len(runs)


def labels(spec, n):
    if not spec:
        return [str(i) for i in range(n)]
    path, _, name = spec.rpartition(':')
    with open(path) as f:
        rows = [r for r in csv.DictReader(f) if r['load'] == name and (r['draft_n'] or '0') not in ('', '0')]
    out = [f"{i}:{r['kind']}/{r['pass']}/{r['depth']}" for i, r in enumerate(rows)]
    if len(out) != n:
        print(f'note: {path} has {len(out)} drafting requests in load {name}, the dump {n}', file=sys.stderr)
    return out + [str(i) for i in range(len(out), n)]


def tokens(task):
    """position -> token taken, from a request's steps"""
    t = {}
    for d in task:
        t.setdefault(d['pos'], d['last'])
        for i, x in enumerate(d['sampled']):
            t.setdefault(d['pos'] + 1 + i, x)
    return t


def first_part(ta, tb):
    for p in sorted(set(ta) & set(tb)):
        if ta[p] != tb[p]:
            return p
    return None


def key(d):
    return (d['pos'], d['last'], tuple(d['draft']))


def draft_set(d):
    return [sorted(zip(c, p)) for c, p in zip(d.get('cand', []), d.get('p', []))]


def numbers_differ(x, y):
    """the fields whose numbers differ; and whether only the draft's candidate order differs"""
    diff = []
    if draft_set(x) != draft_set(y):
        diff.append('draft p')
    n = min(len(x.get('tgt_p', [])), len(y.get('tgt_p', [])))
    if x.get('tgt_ids', [])[:n] != y.get('tgt_ids', [])[:n]:
        diff.append('target ids')
    if x.get('tgt_p', [])[:n] != y.get('tgt_p', [])[:n]:
        diff.append('target p')
    m = min(len(x.get('tgt_ps', [])), len(y.get('tgt_ps', [])), len(x['sampled']), len(y['sampled']))
    k = 0
    while k < m and x['sampled'][k] == y['sampled'][k]:
        k += 1
    if x.get('tgt_ps', [])[:k] != y.get('tgt_ps', [])[:k]:
        diff.append('taken p')
    order = not diff and (x.get('cand') != y.get('cand') or x.get('p') != y.get('p'))
    return diff, order


def maxdiff(x, y):
    m = 0.0
    for r1, r2 in zip(x.get('tgt_p', []), y.get('tgt_p', [])):
        for u, v in zip(r1, r2):
            m = max(m, abs(u - v))
    return m


def ties(tasks):
    c = {'rows': 0, 'tie': 0, 'tie_taken': 0, 'tie_top2': 0, 'draft_rows': 0, 'draft_tie': 0}
    for task in tasks:
        for d in task:
            for i, row in enumerate(d.get('tgt_p', [])):
                c['rows'] += 1
                vals = [v for v in row if v > 0]
                if len(vals) != len(set(vals)):
                    c['tie'] += 1
                    if len(row) > 1 and row[0] == row[1]:
                        c['tie_top2'] += 1
                    ids = d['tgt_ids'][i]
                    if i < len(d['sampled']) and d['sampled'][i] in ids:
                        pt = row[ids.index(d['sampled'][i])]
                        if pt > 0 and vals.count(pt) > 1:
                            c['tie_taken'] += 1
            for row in d.get('p', []):
                c['draft_rows'] += 1
                vals = [v for v in row if v > 0]
                if len(vals) != len(set(vals)):
                    c['draft_tie'] += 1
    return c


def brief(d):
    s = {k: d.get(k) for k in ('task', 'pos', 'last', 'draft', 'sampled', 'n_acc', 'verify', 'pick')}
    s['tgt'] = [list(zip(i, p)) for i, p in zip(d.get('tgt_ids', []), d.get('tgt_p', []))]
    s['draft_cand'] = [list(zip(c, p)) for c, p in zip(d.get('cand', []), d.get('p', []))]
    return json.dumps(s)


def compare(ta, tb, name):
    ka = tokens(ta)
    kb = tokens(tb)
    part = first_part(ka, kb)
    ib = {}
    for d in tb:
        ib.setdefault(key(d), d)
    r = OrderedDict(pair=name, temp=ta[0]['temp'], n_prompt=ta[0]['n_prompt'], steps_a=len(ta), steps_b=len(tb),
                    paired=0, compared=0, part_pos=part if part is not None else '', first_num='', num_fields='',
                    first_tok='', order=0, n_num=0, max_dp=0.0)
    if ta[0]['n_prompt'] != tb[0]['n_prompt'] or ta[0]['temp'] != tb[0]['temp']:
        r['note'] = f"other request: n_prompt {ta[0]['n_prompt']}/{tb[0]['n_prompt']}, temp {ta[0]['temp']}/{tb[0]['temp']}"
    shown = 0
    for d in ta:
        e = ib.get(key(d))
        if e is None:
            continue
        r['paired'] += 1
        if part is not None and d['pos'] >= part:
            continue  # the replies differ before this step's last token: other text
        r['compared'] += 1
        diff, order = numbers_differ(d, e)
        r['order'] += order
        r['max_dp'] = max(r['max_dp'], maxdiff(d, e))
        if diff:
            r['n_num'] += 1
            if r['first_num'] == '':
                r['first_num'], r['num_fields'] = d['pos'], '+'.join(diff)
        if d['sampled'] != e['sampled'] and r['first_tok'] == '':
            r['first_tok'] = d['pos']
        if (diff or d['sampled'] != e['sampled']) and shown < A.show:
            shown += 1
            print(f'  {name} differing step at pos {d["pos"]} ({"+".join(diff) or "tokens only"}):')
            print(f'    A {brief(d)}')
            print(f'    B {brief(e)}')
    return r


def main():
    ta, na = load(A.a)
    la = labels(A.labels[0] if A.labels else '', len(ta))
    pairs = []
    if A.within:
        idx = [int(x) for x in A.within.split(',')]
        for j in idx[1:]:
            pairs.append((ta[idx[0]], ta[j], f'{la[idx[0]]}~{la[j]}'))
        tb, lb = None, None
    else:
        if not A.b:
            sys.exit('give B, or --within')
        tb, nb = load(A.b)
        lb = labels(A.labels[1] if len(A.labels) > 1 else '', len(tb))
        if len(ta) != len(tb):
            print(f'note: {len(ta)} requests in A, {len(tb)} in B; the first {min(len(ta), len(tb))} are paired')
        for i in range(min(len(ta), len(tb))):
            pairs.append((ta[i], tb[i], la[i] if la[i] == lb[i] else f'{la[i]}|{lb[i]}'))
    rows = [compare(x, y, n) for x, y, n in pairs]
    cols = list(rows[0].keys()) if rows else []
    if any('note' in r for r in rows) and 'note' not in cols:
        cols.append('note')
    print('\t'.join(cols))
    for r in rows:
        print('\t'.join(f'{r.get(c, ""):.5g}' if isinstance(r.get(c), float) else str(r.get(c, '')) for c in cols))
    for nm, t in (('A', ta), ('B', tb)):
        if t is None:
            continue
        g = ties([x for x in t if x[0]['temp'] == 0])
        s = ties([x for x in t if x[0]['temp'] != 0])
        print(f'ties in {nm}: greedy requests {json.dumps(g)}; sampled requests {json.dumps(s)}')
    if A.tsv:
        with open(A.tsv, 'w') as f:
            f.write('\t'.join(cols) + '\n')
            for r in rows:
                f.write('\t'.join(f'{r.get(c, ""):.5g}' if isinstance(r.get(c), float) else str(r.get(c, ''))
                                  for c in cols) + '\n')


main()
