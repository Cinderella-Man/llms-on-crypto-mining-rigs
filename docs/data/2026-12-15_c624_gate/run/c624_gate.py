#!/usr/bin/env python3
"""c624_gate.py: C624's offline gate (registry Q1109). How often could the first card start the next draft window early?

Two decode windows in flight on a layer split: while the last cards verify window k (the last token plus three drafted
tokens), the first card already starts window k + 1 on a guess. The guess holds only if all three drafts of window k are
kept and the bonus token (the main model's own token after them) equals the draft's fourth token, which the draft can
chain past its window. This script counts that share on recorded steps. Standard library only, no GPU, no model:

  python3 -I c624_gate.py --out DIR \
      --dump LABEL=dump.jsonl[.gz] ...      LLAMA_SPEC_DUMP files, one JSON line per verify step
      --agent LABEL=res/<arm> ...           agent-check result folders: <task>/a*/metrics_{before,after}.txt
      --cond LABEL,LABEL,...                dumps (drafting 4 or more) whose conditional rate scales the 3-draft counts
      [--min-steps 10] [--floors 0,0.05,0.1,0.2,0.3,0.5] [--slim DIR]

--slim DIR writes each dump as DIR/<label>.jsonl.gz with only the fields this script reads (the drafted tokens, n_acc,
the position, the request and the drafter's probability of each drafted token as "p": [[q]], "pick": [0]); the script
reads those files as it reads full dumps and gives the same tables.

What each source gives:
- A dump drafting 4 or more tokens holds the event itself: n_acc >= 4 means the first three drafts and the fourth
  were kept under the same acceptance test, and the fourth draft is the 3-token window's bonus token. Exact.
- A dump drafting 3 tokens, and an agent check's per-position counters, give only "all three kept" (n_acc = 3), an
  upper bound of the event. Times the conditional rate P(fourth kept | first three kept) of the --cond dumps it gives
  the event's share as an estimate (marked est.).
Steps whose draft was cut short (a reply's end) count as steps without the event.

Outputs in DIR: loads.tsv, requests.tsv, depth.tsv, sessions.tsv, floors.tsv, position.tsv and tables.md.
"""
import argparse
import collections
import glob
import gzip
import json
import os
import re
import statistics
import sys

DEPTH_BINS = [(0, 4096), (4096, 8192), (8192, 16384), (16384, 32768), (32768, None)]


def opener(path):
    return gzip.open(path, 'rt') if path.endswith('.gz') else open(path)


def bin_name(lo, hi):
    return f'{lo:,}-{hi - 1:,}' if hi else f'{lo:,} and more'


def depth_bin(pos):
    for lo, hi in DEPTH_BINS:
        if pos >= lo and (hi is None or pos < hi):
            return bin_name(lo, hi)
    raise ValueError(pos)


def pct(a, b):
    return f'{100.0 * a / b:.2f} %' if b else '-'


def quart(values):
    """min, lower quartile, median, upper quartile, max (inclusive quartiles), as percentages."""
    v = sorted(values)
    if len(v) == 1:
        return [v[0]] * 5
    q = statistics.quantiles(v, n=4, method='inclusive')
    return [v[0], q[0], q[1], q[2], v[-1]]


def chain_conf(d, n):
    """The drafter's probability of its first n drafted tokens, multiplied. A drafted token outside the dump's top k
    (pick == k) takes the last listed probability, an upper bound."""
    conf = 1.0
    for i in range(n):
        p = d['p'][i]
        k = d['pick'][i]
        conf *= p[k] if k < len(p) else p[-1]
    return conf


def slim_step(d):
    q = []
    for i in range(len(d['draft'])):
        p, k = d['p'][i], d['pick'][i]
        q.append([p[k] if k < len(p) else p[-1]])
    return {'run': d['run'], 'task': d['task'], 'temp': d['temp'], 'verify': d['verify'], 'pos': d['pos'],
            'n_prompt': d['n_prompt'], 'draft': d['draft'], 'n_acc': d['n_acc'], 'p': q, 'pick': [0] * len(q)}


def read_dump(label, path, floors, slim_dir=None):
    steps = []
    for line in opener(path):
        line = line.strip()
        if not line:
            continue
        d = json.loads(line)
        steps.append(d)
    if not steps:
        sys.exit(f'{path}: no steps')
    if slim_dir:
        with gzip.open(os.path.join(slim_dir, f'{label}.jsonl.gz'), 'wt') as f:
            for d in steps:
                f.write(json.dumps(slim_step(d), separators=(',', ':')) + '\n')
    n_max = max(len(d['draft']) for d in steps)
    load = {'label': label, 'file': os.path.basename(path), 'n_max': n_max, 'steps': len(steps)}
    load['runs'] = len({d['run'] for d in steps})
    load['requests'] = len({(d['run'], d['task']) for d in steps})
    load['temps'] = ' '.join(f'{t}:{c}' for t, c in sorted(collections.Counter(d['temp'] for d in steps).items()))
    load['verify'] = ' '.join(sorted({d['verify'] for d in steps}))
    load['short'] = sum(1 for d in steps if len(d['draft']) < n_max)
    load['kept3'] = sum(1 for d in steps if d['n_acc'] >= 3)
    load['event'] = sum(1 for d in steps if d['n_acc'] >= 4) if n_max >= 4 else None
    # reach: steps keeping at least j drafts, j = 1..n_max (the chain, for position.tsv)
    load['reach'] = [sum(1 for d in steps if d['n_acc'] >= j) for j in range(0, n_max + 1)]
    # per request and per depth, split by temperature too
    req = collections.OrderedDict()
    dep = collections.OrderedDict((bin_name(lo, hi), [0, 0, 0]) for lo, hi in DEPTH_BINS)
    for d in steps:
        key = (d['run'], d['task'])
        r = req.setdefault(key, {'temp': d['temp'], 'pos0': d['pos'], 'n_prompt': d['n_prompt'],
                                 'steps': 0, 'kept3': 0, 'event': 0})
        r['steps'] += 1
        r['kept3'] += d['n_acc'] >= 3
        r['event'] += d['n_acc'] >= 4
        b = dep[depth_bin(d['pos'])]
        b[0] += 1
        b[1] += d['n_acc'] >= 3
        b[2] += d['n_acc'] >= 4
    load['req'] = req
    load['dep'] = dep
    by_temp = collections.OrderedDict()
    for d in steps:
        t = by_temp.setdefault(d['temp'], [0, 0, 0])
        t[0] += 1
        t[1] += d['n_acc'] >= 3
        t[2] += d['n_acc'] >= 4
    load['by_temp'] = by_temp
    # confidence floors: guess the next window only when the draft's chain of 4 is at least as probable as the floor
    if n_max >= 4:
        fl = []
        for f in floors:
            tried = held = 0
            for d in steps:
                if len(d['draft']) < 4 or chain_conf(d, 4) < f:
                    continue
                tried += 1
                held += d['n_acc'] >= 4
            fl.append((f, tried, held))
        load['floors'] = fl
    return load


METRIC = re.compile(r'^llamacpp:(spec_decode_num_drafts_total|spec_decode_num_draft_tokens_total|'
                    r'spec_decode_num_accepted_tokens_per_pos_total\{position="(\d+)"\})\s+(\S+)')


def read_metrics(path):
    m = {}
    for line in open(path):
        g = METRIC.match(line)
        if not g:
            continue
        name, posn, val = g.group(1), g.group(2), float(g.group(3))
        m[f'pos{posn}' if posn is not None else name] = val
    return m


def read_agent(label, resdir):
    tasks = []
    for a in sorted(glob.glob(os.path.join(resdir, '*', 'a*'))):
        before, after = os.path.join(a, 'metrics_before.txt'), os.path.join(a, 'metrics_after.txt')
        if not (os.path.exists(before) and os.path.exists(after)):
            continue
        mb, ma = read_metrics(before), read_metrics(after)
        delta = {k: ma.get(k, 0) - mb.get(k, 0) for k in ma}
        if 'pos3' in delta and delta['pos3'] > 0:
            sys.exit(f'{a}: a fourth draft position was kept: not a 3-token draft')
        res = {}
        rj = os.path.join(a, 'result.json')
        if os.path.exists(rj):
            res = json.load(open(rj))
        tasks.append({'arm': label, 'task': os.path.basename(os.path.dirname(a)), 'attempt': os.path.basename(a),
                      'steps': int(delta.get('spec_decode_num_drafts_total', 0)),
                      'drafted': int(delta.get('spec_decode_num_draft_tokens_total', 0)),
                      'kept1': int(delta.get('pos0', 0)), 'kept2': int(delta.get('pos1', 0)),
                      'kept3': int(delta.get('pos2', 0)),
                      'turns': res.get('turns', ''), 'generated': res.get('generated', ''),
                      'success': res.get('success', '')})
    if not tasks:
        sys.exit(f'{resdir}: no task with metrics_before.txt and metrics_after.txt')
    return tasks


def write_tsv(path, header, rows):
    with open(path, 'w') as f:
        f.write('\t'.join(header) + '\n')
        for r in rows:
            f.write('\t'.join(str(x) for x in r) + '\n')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump', action='append', default=[], metavar='LABEL=FILE')
    ap.add_argument('--agent', action='append', default=[], metavar='LABEL=DIR')
    ap.add_argument('--cond', default='', help='comma-separated dump labels (drafting 4 or more) for the conditional')
    ap.add_argument('--min-steps', type=int, default=10, help='requests with fewer steps leave the per-request spread')
    ap.add_argument('--floors', default='0,0.05,0.1,0.2,0.3,0.5')
    ap.add_argument('--slim', help='write each dump\'s slim copy to this folder')
    a = ap.parse_args()
    floors = [float(x) for x in a.floors.split(',')]
    os.makedirs(a.out, exist_ok=True)
    if a.slim:
        os.makedirs(a.slim, exist_ok=True)

    loads = [read_dump(*s.split('=', 1), floors, a.slim) for s in a.dump]
    by_label = {L['label']: L for L in loads}
    arms = [read_agent(*s.split('=', 1)) for s in a.agent]

    cond_labels = [c for c in a.cond.split(',') if c]
    c_num = c_den = 0
    for c in cond_labels:
        L = by_label[c]
        if L['n_max'] < 4:
            sys.exit(f'--cond {c}: drafts {L["n_max"]}, needs 4 or more')
        c_num += L['event']
        c_den += L['kept3']
    cond = c_num / c_den if c_den else None

    md = ['# C624 gate: tables', '',
          'The event: all three drafts of a 4-token window kept and the bonus token equal to the draft\'s fourth '
          'token, so the first card could have started the next window early. "Kept 3" is n_acc = 3 of a 3-token '
          'draft (or n_acc >= 3 of a longer one), the event\'s upper bound. Shares are over all verify steps.', '']
    if cond is not None:
        md += [f'Conditional rate P(fourth kept | first three kept) from {", ".join(cond_labels)}: '
               f'{c_num:,} of {c_den:,} = {cond:.4f}.', '']

    # loads
    rows = []
    md += ['## Per load', '',
           '| Load | Drafts | Requests | Verify steps | Short drafts | Kept 3 | Share kept 3 | Event | Share (event) | '
           'P(4th given 3) |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for L in loads:
        if L['event'] is not None:
            ev, sh, cnd = f'{L["event"]:,}', pct(L['event'], L['steps']), f'{L["event"] / L["kept3"]:.4f}'
        elif cond is not None:
            ev, sh, cnd = 'est.', f'est. {100.0 * L["kept3"] / L["steps"] * cond:.2f} %', ''
        else:
            ev, sh, cnd = '', '', ''
        md.append(f'| {L["label"]} | {L["n_max"]} | {L["requests"]} | {L["steps"]:,} | {L["short"]} | '
                  f'{L["kept3"]:,} | {pct(L["kept3"], L["steps"])} | {ev} | {sh} | {cnd} |')
        rows.append([L['label'], L['file'], L['n_max'], L['runs'], L['requests'], L['steps'], L['short'], L['temps'],
                     L['verify'], L['kept3'], L['event'] if L['event'] is not None else '',
                     f'{L["kept3"] / L["steps"]:.6f}',
                     f'{L["event"] / L["steps"]:.6f}' if L['event'] is not None else
                     (f'est.{L["kept3"] / L["steps"] * cond:.6f}' if cond is not None else '')])
    write_tsv(os.path.join(a.out, 'loads.tsv'),
              ['load', 'file', 'drafts', 'runs', 'requests', 'steps', 'short_drafts', 'temps', 'verify', 'kept3',
               'event', 'share_kept3', 'share_event'], rows)
    md.append('')

    # by temperature
    md += ['## Per load and temperature', '', '| Load | Temperature | Verify steps | Kept 3 | Share kept 3 | Share (event) |',
           '|---|---:|---:|---:|---:|---:|']
    for L in loads:
        for t, (n, k3, ev) in L['by_temp'].items():
            sh = pct(ev, n) if L['n_max'] >= 4 else (f'est. {100.0 * k3 / n * cond:.2f} %' if cond is not None else '')
            md.append(f'| {L["label"]} | {t} | {n:,} | {k3:,} | {pct(k3, n)} | {sh} |')
    md.append('')

    # per request
    rows = []
    md += [f'## Per request (requests with {a.min_steps} or more verify steps)', '',
           '| Load | Requests | Left out (fewer steps) | Measure | Min | Lower quartile | Median | Upper quartile | Max | '
           'Requests below 10 % |', '|---|---:|---:|---|---:|---:|---:|---:|---:|---:|']
    for L in loads:
        shares_k3, shares_ev, left = [], [], 0
        for (run, task), r in L['req'].items():
            rows.append([L['label'], run, task, r['temp'], r['n_prompt'], r['pos0'], r['steps'], r['kept3'],
                         r['event'] if L['n_max'] >= 4 else '', f'{r["kept3"] / r["steps"]:.6f}',
                         f'{r["event"] / r["steps"]:.6f}' if L['n_max'] >= 4 else ''])
            if r['steps'] < a.min_steps:
                left += 1
                continue
            shares_k3.append(100.0 * r['kept3'] / r['steps'])
            if L['n_max'] >= 4:
                shares_ev.append(100.0 * r['event'] / r['steps'])
        for name, sh in (('kept 3', shares_k3), ('event', shares_ev)):
            if not sh:
                continue
            q = quart(sh)
            md.append(f'| {L["label"]} | {len(sh)} | {left} | {name} | ' + ' | '.join(f'{x:.2f} %' for x in q) +
                      f' | {sum(1 for x in sh if x < 10.0)} |')
    write_tsv(os.path.join(a.out, 'requests.tsv'),
              ['load', 'run', 'task', 'temp', 'n_prompt', 'first_pos', 'steps', 'kept3', 'event', 'share_kept3',
               'share_event'], rows)
    md.append('')

    # by depth
    rows = []
    md += ['## By context depth (the step\'s position)', '',
           '| Load | Depth, tokens | Verify steps | Kept 3 | Share kept 3 | Event | Share (event) |',
           '|---|---|---:|---:|---:|---:|---:|']
    for L in loads:
        for name, (n, k3, ev) in L['dep'].items():
            if not n:
                continue
            e = ev if L['n_max'] >= 4 else None
            md.append(f'| {L["label"]} | {name} | {n:,} | {k3:,} | {pct(k3, n)} | '
                      f'{f"{e:,}" if e is not None else ""} | {pct(e, n) if e is not None else ""} |')
            rows.append([L['label'], name, n, k3, e if e is not None else '', f'{k3 / n:.6f}',
                         f'{e / n:.6f}' if e is not None else ''])
    write_tsv(os.path.join(a.out, 'depth.tsv'),
              ['load', 'depth', 'steps', 'kept3', 'event', 'share_kept3', 'share_event'], rows)
    md.append('')

    # the chain by draft position
    rows = []
    md += ['## The chain by draft position: share of steps keeping at least j drafts', '',
           '| Load | ' + ' | '.join(f'j = {j}' for j in range(1, max(L['n_max'] for L in loads) + 1)) + ' |',
           '|---|' + '---:|' * max(L['n_max'] for L in loads)]
    for L in loads:
        n = L['steps']
        cells = [pct(L['reach'][j], n) for j in range(1, L['n_max'] + 1)]
        cells += [''] * (max(X['n_max'] for X in loads) - L['n_max'])
        md.append(f'| {L["label"]} | ' + ' | '.join(cells) + ' |')
        for j in range(1, L['n_max'] + 1):
            cnd = L['reach'][j] / L['reach'][j - 1] if L['reach'][j - 1] else 0
            rows.append([L['label'], j, L['reach'][j], n, f'{L["reach"][j] / n:.6f}', f'{cnd:.6f}'])
    write_tsv(os.path.join(a.out, 'position.tsv'),
              ['load', 'j', 'steps_keeping_j', 'steps', 'share', 'conditional_on_j_minus_1'], rows)
    md.append('')

    # confidence floors
    rows = []
    fl_loads = [L for L in loads if 'floors' in L]
    if fl_loads:
        md += ['## A confidence floor: guess the next window only when the draft\'s chain of four is that probable', '',
               'Chain probability: the drafter\'s probability of each of its first four drafted tokens, multiplied. '
               'Tried, held and missed are shares of all verify steps; a miss is a guessed window thrown away.', '',
               '| Load | Floor | Tried | Held | Missed | Held of tried |', '|---|---:|---:|---:|---:|---:|']
        for L in fl_loads:
            n = L['steps']
            for f, tried, held in L['floors']:
                md.append(f'| {L["label"]} | {f:g} | {pct(tried, n)} | {pct(held, n)} | {pct(tried - held, n)} | '
                          f'{pct(held, tried)} |')
                rows.append([L['label'], f, n, tried, held, tried - held])
        md.append('')
    write_tsv(os.path.join(a.out, 'floors.tsv'), ['load', 'floor', 'steps', 'tried', 'held', 'missed'], rows)

    # agent sessions
    rows = []
    if arms:
        md += ['## Whole agent sessions (agent check, 3-token draft): per arm', '',
               '| Arm | Tasks | Verify steps | Kept 3 | Share kept 3 | Share (event), est. |',
               '|---|---:|---:|---:|---:|---:|']
        all_steps = all_k3 = 0
        all_task_shares = []
        for tasks in arms:
            n = sum(t['steps'] for t in tasks)
            k3 = sum(t['kept3'] for t in tasks)
            all_steps += n
            all_k3 += k3
            est = f'est. {100.0 * k3 / n * cond:.2f} %' if cond is not None and n else ''
            md.append(f'| {tasks[0]["arm"]} | {len(tasks)} | {n:,} | {k3:,} | {pct(k3, n)} | {est} |')
            for t in tasks:
                sh = t['kept3'] / t['steps'] if t['steps'] else 0
                all_task_shares.append(100.0 * sh)
                rows.append([t['arm'], t['task'], t['attempt'], t['turns'], t['generated'], t['success'], t['steps'],
                             t['drafted'], t['kept1'], t['kept2'], t['kept3'], f'{sh:.6f}',
                             f'{sh * cond:.6f}' if cond is not None else ''])
        est = f'est. {100.0 * all_k3 / all_steps * cond:.2f} %' if cond is not None else ''
        md.append(f'| all | {len(all_task_shares)} | {all_steps:,} | {all_k3:,} | {pct(all_k3, all_steps)} | {est} |')
        md += ['', '### Per task session', '',
               '| Sessions | Measure | Min | Lower quartile | Median | Upper quartile | Max | Sessions below 10 % |',
               '|---:|---|---:|---:|---:|---:|---:|---:|']
        q = quart(all_task_shares)
        md.append(f'| {len(all_task_shares)} | kept 3 | ' + ' | '.join(f'{x:.2f} %' for x in q) +
                  f' | {sum(1 for x in all_task_shares if x < 10.0)} |')
        if cond is not None:
            qe = [x * cond for x in q]
            md.append(f'| {len(all_task_shares)} | event, est. | ' + ' | '.join(f'{x:.2f} %' for x in qe) +
                      f' | {sum(1 for x in all_task_shares if x * cond < 10.0)} |')
        md.append('')
    write_tsv(os.path.join(a.out, 'sessions.tsv'),
              ['arm', 'task', 'attempt', 'turns', 'generated', 'success', 'steps', 'drafted', 'kept1', 'kept2', 'kept3',
               'share_kept3', 'share_event_est'], rows)

    open(os.path.join(a.out, 'tables.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
