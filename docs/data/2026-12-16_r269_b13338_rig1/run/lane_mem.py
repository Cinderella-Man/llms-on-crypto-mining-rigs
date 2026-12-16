#!/usr/bin/env python3
"""R269: each card's memory per deep-lane load, after the load and at its peak, and the candidate's difference per card.

    python3 -I lane_mem.py OUT [--out-dir DIR] [--control ref] [--arm new]

OUT is a collected deep-lane folder (bench/deep_lane: loads.tsv, fit_<load>.txt, cards.csv or cards.csv.gz). Writes to
DIR (default OUT):
  mem_cards.tsv  one line per load and card: MiB used with the server up (fit_<load>.txt, nvidia-smi after the load), the
                 most MiB the card log saw from the load's start to the next load's start (the last load: to the log's
                 end), the card's total and what the peak left free
  mem_diff.tsv   per card and measure, the timed loads of each arm by value, the arm's mean minus the control's, and the
                 class by the deep lane's rule (the spread is the larger of the two arms' max minus min; a loss when the
                 arm holds more by more than the spread, a gain when less by more, negligible otherwise); then the
                 least free MiB at the peak of any card in each arm's loads
"""
import argparse
import csv
import datetime
import gzip
import os

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--out-dir')
ap.add_argument('--control', default='ref')
ap.add_argument('--arm', default='new')
a = ap.parse_args()
DST = a.out_dir or a.out
loads = list(csv.DictReader(open(os.path.join(a.out, 'loads.tsv')), delimiter='\t'))
t0 = [datetime.datetime.fromisoformat(r['started']).timestamp() for r in loads]
p = os.path.join(a.out, 'cards.csv')
f = open(p) if os.path.exists(p) else gzip.open(p + '.gz', 'rt')
samples = []  # (epoch, [used MiB per card])
hdr = None
for line in f:
    if line.startswith('#'):
        continue
    row = line.rstrip('\n').split(',')
    if hdr is None:
        hdr = row
        cols = [i for i, h in enumerate(hdr) if h.endswith('_used_mib')]
        continue
    try:
        samples.append((float(row[0]), [int(float(row[i])) for i in cols]))
    except (ValueError, IndexError):
        pass
ncards = len(cols)
rows = []
for i, r in enumerate(loads):
    name, arm = r['load'], r['arm']
    after, total = {}, {}
    fp = os.path.join(a.out, f'fit_{name}.txt')
    if os.path.exists(fp):
        for line in open(fp):
            parts = [x.strip() for x in line.split(',')]
            if len(parts) == 3 and all(x.isdigit() for x in parts):
                after[int(parts[0])], total[int(parts[0])] = int(parts[1]), int(parts[2])
    end = t0[i + 1] if i + 1 < len(loads) else float('inf')
    win = [s for s in samples if t0[i] <= s[0] < end]
    for c in range(ncards):
        peak = max((s[1][c] for s in win), default=None)
        tot = total.get(c, 6144)
        rows.append(dict(load=name, arm=arm, timed=r['timed'], card=c, after_load_mib=after.get(c, ''),
                         peak_mib='' if peak is None else peak, total_mib=tot,
                         free_at_peak_mib='' if peak is None else tot - peak))
with open(os.path.join(DST, 'mem_cards.tsv'), 'w') as o:
    keys = list(rows[0])
    o.write('\t'.join(keys) + '\n')
    for r in rows:
        o.write('\t'.join(str(r[k]) for k in keys) + '\n')
timed = [r for r in rows if r['timed'] == '1']
out = ['card\tmeasure\t%s_loads\t%s_loads\tdiff_mib\tspread_mib\tclass' % (a.arm, a.control)]
for c in range(ncards):
    for m in ('after_load_mib', 'peak_mib'):
        v = lambda arm: [int(r[m]) for r in timed if r['arm'] == arm and r['card'] == c and r[m] != '']
        x, y = v(a.arm), v(a.control)
        if not x or not y:
            continue
        d = sum(x) / len(x) - sum(y) / len(y)
        sp = max(max(x) - min(x), max(y) - min(y))
        cls = 'negligible' if abs(d) <= sp + 1e-9 else ('gain' if d < 0 else 'loss')
        out.append(f"{c}\t{m}\t{' '.join(map(str, x))}\t{' '.join(map(str, y))}\t{d:+.1f}\t{sp}\t{cls}")
for arm in (a.control, a.arm):
    fr = [(int(r['free_at_peak_mib']), r['card'], r['load']) for r in timed if r['arm'] == arm and r['free_at_peak_mib'] != '']
    if fr:
        m = min(fr)
        out.append(f'# {arm}: least free at a peak {m[0]} MiB (card {m[1]}, load {m[2]})')
open(os.path.join(DST, 'mem_diff.tsv'), 'w').write('\n'.join(out) + '\n')
print('\n'.join(out))
