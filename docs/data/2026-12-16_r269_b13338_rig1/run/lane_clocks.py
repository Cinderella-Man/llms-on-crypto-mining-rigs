#!/usr/bin/env python3
"""R269: the cards' clocks per timed deep-lane load, in R260's clocks.tsv form (docs/data/2026-12-15_r260_flint_b12723).

    python3 -I lane_clocks.py OUT [--out-dir DIR] [--keep DIR]

OUT is a collected deep-lane folder (loads.tsv, cards.csv or cards.csv.gz). For each timed load, scripts/card_table.py
summarises the card log from the server up (the load's `started` plus `load_s`) to the next load's start (the last
load: the log's end), and this writes one line per load to DIR/clocks.tsv (default OUT): the mean of the nine cards'
busy SM clock medians, each card's median, busy samples below 1,800 MHz, busy samples, busy samples with the power cap
as a clock reason, peak power, and each card's most memory used. --keep DIR keeps card_table.py's per-load tables.
Run from the repository's root (it calls scripts/card_table.py). Standard library only.
"""
import argparse
import csv
import datetime
import os
import subprocess
import sys
import tempfile

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--out-dir')
ap.add_argument('--keep')
a = ap.parse_args()
DST = a.out_dir or a.out
cards = os.path.join(a.out, 'cards.csv')
if not os.path.exists(cards):
    cards += '.gz'
loads = list(csv.DictReader(open(os.path.join(a.out, 'loads.tsv')), delimiter='\t'))
keep = a.keep or tempfile.mkdtemp()
os.makedirs(keep, exist_ok=True)
rows = ['load\tsm_busy_median_mean_mhz\tsm_busy_median_per_card_mhz\tbusy_samples_below_1800\tbusy_samples\t'
        'busy_samples_power_cap\tpeak_w\tmost_mib_per_card']
for i, r in enumerate(loads):
    if r['timed'] != '1':
        continue
    up = datetime.datetime.fromisoformat(r['started']).timestamp() + float(r['load_s'])
    cmd = [sys.executable, '-I', 'scripts/card_table.py', cards, '--since', f'{up:.0f}',
           '--tsv', os.path.join(keep, f'cards_{r["load"]}.tsv'), '--out', os.path.join(keep, f'cards_{r["load"]}.md')]
    if i + 1 < len(loads):
        cmd += ['--until', f'{datetime.datetime.fromisoformat(loads[i + 1]["started"]).timestamp():.0f}']
    subprocess.run(cmd, check=True)
    t = list(csv.DictReader(open(os.path.join(keep, f'cards_{r["load"]}.tsv')), delimiter='\t'))
    med = [int(float(x['sm_busy_median'])) for x in t]
    rows.append('\t'.join([r['load'], f'{sum(med) / len(med):.1f}', ' '.join(map(str, med)),
                           str(sum(int(x['busy_below_1800']) for x in t)), str(sum(int(x['busy']) for x in t)),
                           str(sum(int(x['busy_reason_power_cap']) for x in t)),
                           f'{max(float(x["peak_w"]) for x in t):.2f}', ' '.join(x['most_mib'] for x in t)]))
open(os.path.join(DST, 'clocks.tsv'), 'w').write('\n'.join(rows) + '\n')
print('\n'.join(rows))
