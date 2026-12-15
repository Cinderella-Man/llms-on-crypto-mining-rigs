#!/usr/bin/env python3
# C624 (Q1109): the tables of the lookahead's checks from run.sh's work folder (standard library only).
# Usage: python3 -I tables.py <work dir W of run.sh> <output folder> [<load folder> ...] (default: load)
# Reads: cpu/ctest.log (test-llama-context through ctest: 43 = LLAMA_RS_REPLAY unset, 44 = set), ctx/*.log (the same
# test on a card), load/<arm>/reply-*.json, mem.csv, mem-after.csv, memory-lines.txt, metrics.txt and command.txt.
# Writes: cases.tsv, replies.tsv, memory.tsv, tables.md. Nothing here is a speed: the build machine times nothing.
import json
import os
import re
import sys

W, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ANSI = re.compile(r'\x1b\[[0-9;]*m')
CASES = ('rollback', 'rollback_bound', 'store_at', 'store_at_p', 'store_pend', 'store_pend_p', 'lookahead', 'lookahead_p')


def matrix(lines):
    """The per-model rows of test-llama-context's table: {model: {case: result}}."""
    head, rows = None, {}
    for line in lines:
        line = ANSI.sub('', line).rstrip('\n')
        line = re.sub(r'^\d+: ', '', line)
        if line.startswith('Model '):
            head = line.split()[1:]
            continue
        m = re.match(r'^(\S+\.gguf)\s+(.*)$', line)
        if head and m:
            vals = m.group(2).split()
            if len(vals) == len(head):
                rows[m.group(1)] = dict(zip(head, vals))
    return rows


def ctest_parts(path):
    """ctest's log split by test number: {43: [lines], 44: [lines]}."""
    parts = {}
    with open(path, errors='replace') as f:
        for line in f:
            m = re.match(r'^(\d+): ', line)
            if m:
                parts.setdefault(int(m.group(1)), []).append(line)
    return parts


cases_rows = []  # (where, replay, model, case, result)
ct = os.path.join(W, 'cpu', 'ctest.log')
if os.path.exists(ct):
    for num, lines in ctest_parts(ct).items():
        mat = matrix(lines)
        if not mat:
            continue
        replay = 'unset' if num == 43 else 'set' if num == 44 else str(num)
        for model, res in sorted(mat.items()):
            for c in CASES:
                if c in res:
                    cases_rows.append(('processor', replay, model, c, res[c]))
cdir = os.path.join(W, 'ctx')
if os.path.isdir(cdir):
    for name in sorted(os.listdir(cdir)):
        if not name.endswith('.log'):
            continue
        replay = 'set' if name.startswith('on') else 'unset'
        with open(os.path.join(cdir, name), errors='replace') as f:
            mat = matrix(f.readlines())
        for model, res in sorted(mat.items()):
            for c in CASES:
                if c in res:
                    cases_rows.append(('RTX 3090', replay, model, c, res[c]))

with open(os.path.join(OUT, 'cases.tsv'), 'w') as f:
    f.write('where\tLLAMA_RS_REPLAY\tmodel\tcase\tresult\n')
    for r in cases_rows:
        f.write('\t'.join(r) + '\n')

# ------------------------------------------------------------------------------------------------- the server loads
LOADS = sys.argv[3:] or ['load']
order = ['head', 'head-la', 'head-la0', 'head-lanever', 'head-replay', 'head-la-replay', 'head-la0-replay', 'base']


def arms_of(load):
    d = os.path.join(W, load)
    found = sorted(a for a in os.listdir(d) if os.path.isdir(os.path.join(d, a))) if os.path.isdir(d) else []
    return [a for a in order if a in found] + [a for a in found if a not in order]


ldir = os.path.join(W, LOADS[0])
arms = arms_of(LOADS[0])


def reply(arm, p):
    try:
        d = json.load(open(os.path.join(ldir, arm, f'reply-{p}.json')))
    except Exception:
        return None
    t = d.get('timings', {})
    return {
        'tokens': d.get('tokens') or [],
        'text': d.get('content', ''),
        'drafted': t.get('draft_n'), 'accepted': t.get('draft_n_accepted'),
        'steps': t.get('draft_steps'), 'la': t.get('lookahead_n', 0), 'held': t.get('lookahead_held', 0),
        'dropped': t.get('lookahead_dropped', 0), 'n': t.get('predicted_n'),
    }


def env_of(arm):
    try:
        line = open(os.path.join(ldir, arm, 'command.txt')).readline()
    except Exception:
        return ''
    keep = [w for w in line.split() if w.startswith(('LLAMA_SPEC_LOOKAHEAD', 'LLAMA_RS_REPLAY'))]
    # the preset's own LLAMA_ names are not the arm's
    return ' '.join(keep) or 'unset'


rep_rows = []
for load in LOADS:
    ldir = os.path.join(W, load)
    for p in ('code', 'prose', 'sampled'):
        ref = reply('head', p)
        for a in arms_of(load):
            r = reply(a, p)
            if r is None:
                rep_rows.append((load, p, a, env_of(a), '', 'no reply', '', '', '', '', '', ''))
                continue
            if ref is None or p == 'sampled':
                same = ''
            else:
                same = 'the same' if r['tokens'] == ref['tokens'] else 'first difference at token %d' % next(
                    (i for i, (x, y) in enumerate(zip(r['tokens'], ref['tokens'])) if x != y), min(len(r['tokens']), len(ref['tokens'])))
            rep_rows.append((load, p, a, env_of(a), str(len(r['tokens'])), same, str(r['drafted']), str(r['accepted']),
                             str(r['steps'] or ''), str(r['la']), str(r['held']), str(r['dropped'])))
ldir = os.path.join(W, LOADS[0])

with open(os.path.join(OUT, 'replies.tsv'), 'w') as f:
    f.write('pass\trequest\tarm\tswitches\ttokens\ttoken ids against head\tdrafted\taccepted\tsteps\tsecond windows\theld\tdropped\n')
    for r in rep_rows:
        f.write('\t'.join(r) + '\n')


def mem(arm, name):
    try:
        return [l.strip().split(', ') for l in open(os.path.join(ldir, arm, name)) if l.strip()]
    except Exception:
        return []


def stores(arm):
    out = []
    try:
        for l in open(os.path.join(ldir, arm, 'memory-lines.txt'), errors='replace'):
            m = re.search(r"allocated a state store in '([^']+)', ([0-9.]+) MiB", l)
            if m:
                out.append((m.group(1), float(m.group(2))))
    except Exception:
        pass
    return out


def la_lines(arm):
    out = []
    try:
        for l in open(os.path.join(ldir, arm, 'memory-lines.txt'), errors='replace'):
            if 'LOOKAHEAD' in l:
                out.append(re.sub(r'^.*?(LLAMA_SPEC_LOOKAHEAD)', r'\1', l.strip()))
    except Exception:
        pass
    return out


mem_rows = []
for a in arms:
    after_load, after_req = mem(a, 'mem.csv'), mem(a, 'mem-after.csv')
    st = stores(a)
    mem_rows.append((a, env_of(a), ' / '.join(x[1] for x in after_load), ' / '.join(x[1] for x in after_req),
                     '; '.join('%s %.3f' % s for s in st)))
with open(os.path.join(OUT, 'memory.tsv'), 'w') as f:
    f.write('arm\tswitches\tMiB used after the load (cards 0 / 1 / 2)\tafter the requests\tstate stores allocated (MiB)\n')
    for r in mem_rows:
        f.write('\t'.join(r) + '\n')

# ------------------------------------------------------------------------------------------------- tables.md
md = ['# C624: the lookahead\'s checks, as tables.py printed them', '']
if cases_rows:
    md += ['## The recurrent-state cases of `test-llama-context`', '',
           'Models whose result is not SKIP in every case, per place and `LLAMA_RS_REPLAY`:', '']
    for where in ('processor', 'RTX 3090'):
        for replay in ('unset', 'set'):
            sel = [r for r in cases_rows if r[0] == where and r[1] == replay]
            if not sel:
                continue
            models = sorted({r[2] for r in sel if r[4] != 'SKIP'})
            md += ['### %s, LLAMA_RS_REPLAY %s' % (where, replay), '',
                   '| Model | ' + ' | '.join(CASES) + ' |', '|---|' + '---|' * len(CASES)]
            for m in models:
                res = {r[3]: r[4] for r in sel if r[2] == m}
                md.append('| %s | ' % m + ' | '.join(res.get(c, '') for c in CASES) + ' |')
            tot = {c: sum(1 for r in sel if r[3] == c and r[4] == 'OK') for c in CASES}
            fails = {c: sum(1 for r in sel if r[3] == c and r[4] == 'FAIL') for c in CASES}
            md += ['| passed (failed) | ' + ' | '.join('%d (%d)' % (tot[c], fails[c]) for c in CASES) + ' |', '']
if rep_rows:
    md += ['## The server loads: three requests per arm', '',
           '| Pass | Request | Arm | Switches | Tokens | Token ids against `head` | Drafted | Accepted | Steps | Second windows | Held | Dropped |',
           '|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in rep_rows:
        md.append('| ' + ' | '.join(r) + ' |')
    md += ['']
if mem_rows:
    md += ['## Card memory', '', '| Arm | Switches | MiB after the load | MiB after the requests | State stores allocated (MiB) |',
           '|---|---|---|---|---|']
    for r in mem_rows:
        md.append('| ' + ' | '.join(r) + ' |')
    md += ['']
    for a in arms:
        for l in la_lines(a):
            md.append('- %s: `%s`' % (a, l[:300]))
    md += ['']
with open(os.path.join(OUT, 'tables.md'), 'w') as f:
    f.write('\n'.join(md) + '\n')
print('\n'.join(md))
