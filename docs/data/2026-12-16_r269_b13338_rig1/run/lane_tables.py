#!/usr/bin/env python3
"""R269's deep-lane tables: a model's decode step and prompt read of every load by value, classed the b13338 candidate (`new`)
against the base (`ref`), beside the host's memory and swap at each load's start and at its worst. R260's tables
(docs/data/2026-12-15_r260_flint_b12723/run/r260_tables.py) with the model's name a flag (--model) and lane.md in place of
its r260.md; those are R257's tables (docs/data/2026-11-30_r257_b12723_step/run/r257_tables.py) with the prompt
read added.

    python3 -I lane_tables.py OUT [--out-dir DIR] [--model NAME]

OUT is a collected deep-lane folder (bench/deep_lane: requests.csv, loads.tsv, quiet_<load>.txt, fit_<load>.txt,
ram_watchdog-<load>.tsv). Writes to DIR (default OUT):
  steps.tsv   one line per request of every timed load: the step's time, ms (generation time over steps; a step is one
              pass of the main model, its generated tokens minus the draft tokens it accepted; neither Flint's nor Ornith's preset has a draft file, so
              a step is one generated token), with the host's swap
              while the request ran (the RAM watchdog's samples inside the request's window)
  memory.tsv  one line per load: MemAvailable and swap used at the quiet check before the load, the watchdog's first
              sample after the server started, the server up (fit_<load>.txt), and the load's worst (most swap used, least
              MemAvailable, least usable = MemAvailable minus CmaFree, most written to swap within 10 s)
  prompts.tsv one line per request of every timed load that read prompt tokens: tokens read, ms, ms a token, tok/s
  lane.md     the step per depth and pass and over every greedy decode request, the prompt read (the prime at each depth
              above 0, and the 64-token tail each decode's first pass reads), each load by value, and the class; the
              memory per load
  classes_step.tsv  every classed line of lane.md
The class (bench/deep_lane's rule, for a time): the spread is the larger of the two arms' differences between their
slowest and fastest load; `new` is a loss when its mean is above `ref`'s by more than the spread, a gain when below by
more than it, negligible otherwise (a 1e-9 tolerance on the comparison).
"""
import argparse
import csv
import datetime
import os
import re
import statistics

ap = argparse.ArgumentParser()
ap.add_argument('out')
ap.add_argument('--out-dir')
ap.add_argument('--control', default='ref')
ap.add_argument('--arm', default='new')
ap.add_argument('--model', default='Flint')
a = ap.parse_args()
OUT = a.out
DST = a.out_dir or OUT
os.makedirs(DST, exist_ok=True)


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def epoch(t):
    return datetime.datetime.strptime(t, '%Y-%m-%dT%H:%M:%S%z').timestamp()


loads = list(csv.DictReader(open(os.path.join(OUT, 'loads.tsv')), delimiter='\t'))
timed = [ld for ld in loads if ld['timed'] == '1']
arm_of = {ld['load']: ld['arm'] for ld in loads}
reqs = list(csv.DictReader(open(os.path.join(OUT, 'requests.csv'))))


def watchdog(load):
    """The RAM watchdog's samples of a load: (epoch, avail, cma_free, usable, swap_used, swapout_window)."""
    f = os.path.join(OUT, f'ram_watchdog-{load}.tsv')
    rows = []
    if not os.path.exists(f):
        return rows
    for line in open(f):
        if line.startswith('#') or not line.strip():
            continue
        p = line.rstrip('\n').split('\t')
        try:
            rows.append(tuple(float(x) for x in p[:6]))
        except ValueError:
            continue
    return rows


def meminfo(path):
    """MemAvailable and SwapFree in a quiet_ or fit_ file, MiB."""
    d = {}
    if os.path.exists(path):
        for line in open(path):
            m = re.match(r'(MemAvailable|SwapFree):\s+(\d+) kB', line)
            if m:
                d[m.group(1)] = int(m.group(2)) / 1024
    return d


WD = {ld['load']: watchdog(ld['load']) for ld in loads}
# SwapTotal from a quiet check and the watchdog's first sample of the same load (swap used = total - free)
swap_total = None
for ld in loads:
    q = meminfo(os.path.join(OUT, f'quiet_{ld["load"]}.txt'))
    w = WD[ld['load']]
    if 'SwapFree' in q and w:
        swap_total = q['SwapFree'] + w[0][4]
        break


def step(r):
    s = num(r['gen_n']) - (num(r['draft_accepted']) or 0)
    return (num(r['gen_ms']) / s, s) if s > 0 and num(r['gen_ms']) else (None, s)


# steps.tsv
st_rows = []
for r in reqs:
    if r['load'] not in {ld['load'] for ld in timed} or r['kind'] not in ('decode', 'sample'):
        continue
    ms, s = step(r)
    t1 = epoch(r['time'])
    t0 = t1 - float(r['wall_s'])
    w = [x for x in WD[r['load']] if t0 <= x[0] <= t1]
    st_rows.append({'load': r['load'], 'arm': r['arm'], 'kind': r['kind'], 'pass': r['pass'], 'depth': r['depth'],
                    'gen_n': r['gen_n'], 'steps': f'{s:.0f}', 'gen_ms': r['gen_ms'],
                    'step_ms': '' if ms is None else f'{ms:.3f}',
                    'accepted': r['draft_accepted'], 'drafted': r['draft_n'], 'ids_md5': r['ids_md5'],
                    'swap_used_mib_mean': f'{statistics.mean(x[4] for x in w):.0f}' if w else '',
                    'swap_used_mib_max': f'{max(x[4] for x in w):.0f}' if w else '',
                    'swapout_10s_mib_max': f'{max(x[5] for x in w):.0f}' if w else '',
                    'avail_mib_min': f'{min(x[1] for x in w):.0f}' if w else ''})
with open(os.path.join(DST, 'steps.tsv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(st_rows[0].keys()), delimiter='\t')
    wr.writeheader()
    wr.writerows(st_rows)

# memory.tsv
mem_rows = []
for ld in loads:
    n = ld['load']
    q = meminfo(os.path.join(OUT, f'quiet_{n}.txt'))
    fi = meminfo(os.path.join(OUT, f'fit_{n}.txt'))
    w = WD[n]
    used = lambda free: '' if free is None or swap_total is None else f'{swap_total - free:.0f}'
    mem_rows.append({
        'load': n, 'arm': ld['arm'], 'timed': ld['timed'], 'started': ld['started'], 'load_s': ld['load_s'],
        'quiet_avail_mib': f'{q["MemAvailable"]:.0f}' if 'MemAvailable' in q else '',
        'quiet_swap_used_mib': used(q.get('SwapFree')),
        'first_swap_used_mib': f'{w[0][4]:.0f}' if w else '',
        'up_avail_mib': f'{fi["MemAvailable"]:.0f}' if 'MemAvailable' in fi else '',
        'up_swap_used_mib': used(fi.get('SwapFree')),
        'max_swap_used_mib': f'{max(x[4] for x in w):.0f}' if w else '',
        'min_avail_mib': f'{min(x[1] for x in w):.0f}' if w else '',
        'min_usable_mib': f'{min(x[3] for x in w):.0f}' if w else '',
        'max_swapout_10s_mib': f'{max(x[5] for x in w):.0f}' if w else '',
        'samples': len(w)})
with open(os.path.join(DST, 'memory.tsv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(mem_rows[0].keys()), delimiter='\t')
    wr.writeheader()
    wr.writerows(mem_rows)


# the class
def klass(ctl, arm):
    if len(ctl) < 2 or len(arm) < 2:
        return None, None, None, ''
    sp = max(max(ctl) - min(ctl), max(arm) - min(arm))
    d = statistics.mean(arm) - statistics.mean(ctl)
    c = 'loss' if d > sp + 1e-9 else 'gain' if d < -sp - 1e-9 else 'negligible'
    return sp, d, d / statistics.mean(ctl) * 100, c


C, A = a.control, a.arm
order = [ld['load'] for ld in timed]
by = {}
for r in st_rows:
    by.setdefault((r['load'], r['kind'], r['pass'], r['depth']), r)
depths = sorted({int(r['depth']) for r in st_rows})
md = [f'# R269: {a.model}\'s decode step and prompt read on the base 357ead6d8 (`ref`) and the b13338 candidate 9db04e32e (`new`), and the host\'s swap', '',
      f'Loads in order: {", ".join(f"`{n}` ({arm_of[n]})" for n in order)}. A step is one pass of the main model (one generated token: the preset has no draft file); its time '
      'is the request\'s generation time over its steps (generated tokens minus accepted draft tokens). Class of `new` '
      'against `ref` for a time: the spread is the larger of the two arms\' slowest-minus-fastest load; a loss when '
      '`new`\'s mean is above `ref`\'s by more than the spread, a gain when below by more, negligible otherwise.', '',
      '## The step, ms, each load by value', '',
      '| Request | ' + ' | '.join(f'`{n}`' for n in order) + ' | spread | new − ref | class |',
      '|---|' + '---:|' * len(order) + '---:|---:|---|']
cls_rows = []


def line(label, vals):
    ctl = [v for n, v in zip(order, vals) if arm_of[n] == C and v is not None]
    arm = [v for n, v in zip(order, vals) if arm_of[n] == A and v is not None]
    sp, d, pct, c = klass(ctl, arm)
    cells = ' | '.join('—' if v is None else f'{v:.2f}' for v in vals)
    tail = ' | '.join(['—', '—', '—'] if sp is None else [f'{sp:.2f}', f'{d:+.2f} ({pct:+.2f} %)', f'**{c}**'])
    md.append(f'| {label} | {cells} | {tail} |')
    cls_rows.append({'measure': label, **{n: '' if v is None else f'{v:.3f}' for n, v in zip(order, vals)},
                     'spread': '' if sp is None else f'{sp:.3f}', 'diff': '' if d is None else f'{d:.3f}',
                     'diff_pct': '' if pct is None else f'{pct:.2f}', 'class': c})


for d in depths:
    for kind, p, lab in (('decode', '1', 'pass 1'), ('decode', '2', 'pass 2'), ('sample', '3', 'sampler pass')):
        vals = []
        for n in order:
            r = by.get((n, kind, p, str(d)))
            if r is None and kind == 'sample':
                r = next((x for x in st_rows if x['load'] == n and x['kind'] == 'sample' and x['depth'] == str(d)), None)
            vals.append(num(r['step_ms']) if r else None)
        if any(v is not None for v in vals):
            line(f'depth {d:,}, {lab}', vals)


def pooled(n, kinds):
    rs = [r for r in st_rows if r['load'] == n and r['kind'] in kinds and r['step_ms']]
    s = sum(float(r['steps']) for r in rs)
    return sum(float(r['gen_ms']) for r in rs) / s if s else None


line('every greedy decode request (pooled)', [pooled(n, ('decode',)) for n in order])
line('every request with the sampler too (pooled)', [pooled(n, ('decode', 'sample')) for n in order])

# the prompt read: ms a prompt token, each load by value
pr_rows = []
for r in reqs:
    if r['load'] not in {ld['load'] for ld in timed} or r['kind'] not in ('prime', 'decode', 'sample'):
        continue
    pn, pm = num(r['prompt_n']), num(r['prompt_ms'])
    if not pn or not pm:
        continue
    pr_rows.append({'load': r['load'], 'arm': r['arm'], 'kind': r['kind'], 'pass': r['pass'], 'depth': r['depth'],
                    'cache_n': r['cache_n'], 'prompt_n': r['prompt_n'], 'prompt_ms': r['prompt_ms'],
                    'ms_per_token': f'{pm / pn:.3f}', 'tok_s': f'{pn / pm * 1000:.2f}'})
with open(os.path.join(DST, 'prompts.tsv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(pr_rows[0].keys()), delimiter='\t')
    wr.writeheader()
    wr.writerows(pr_rows)
pby = {(r['load'], r['kind'], r['pass'], r['depth']): r for r in pr_rows}
md += ['', '## The prompt read, ms a prompt token, each load by value', '',
       'The prime reads the prompt without its 64-token tail, on top of what the previous depth left in the cache; the '
       'first decode pass at each depth reads the tail. Lower is faster; the class as for the step.', '',
       '| Request | ' + ' | '.join(f'`{n}`' for n in order) + ' | spread | new − ref | class |',
       '|---|' + '---:|' * len(order) + '---:|---:|---|']
for d in depths:
    for kind, p, lab in (('prime', '0', 'prime'), ('decode', '1', 'tail (decode pass 1)')):
        vals = [num(pby[(n, kind, p, str(d))]['ms_per_token']) if (n, kind, p, str(d)) in pby else None for n in order]
        if any(v is not None for v in vals):
            ns = sorted({pby[(n, kind, p, str(d))]['prompt_n'] for n in order if (n, kind, p, str(d)) in pby})
            line(f'depth {d:,}, {lab}, {"/".join(ns)} tokens', vals)

md += ['', '## The host\'s memory per load, MiB', '',
       'Before the load (the quiet check), the server up, and the load\'s worst from the RAM watchdog\'s samples (one a '
       'second): most swap used, least MemAvailable, least usable (MemAvailable minus CmaFree), most written to swap '
       'within 10 s.', '',
       '| Load | arm | before: avail, swap | first sample: swap | up: avail, swap | worst: swap, avail, usable, swap-out 10 s |',
       '|---|---|---|---:|---|---|']
for m in mem_rows:
    md.append(f'| `{m["load"]}` | {m["arm"]} | {m["quiet_avail_mib"]}, {m["quiet_swap_used_mib"]} | '
              f'{m["first_swap_used_mib"]} | {m["up_avail_mib"]}, {m["up_swap_used_mib"]} | '
              f'{m["max_swap_used_mib"]}, {m["min_avail_mib"]}, {m["min_usable_mib"]}, {m["max_swapout_10s_mib"]} |')
md += ['', '## Swap while each decode request ran', '',
       'Per load: the most swap used and the most written to swap within 10 s during any greedy decode request.', '',
       '| Load | arm | pooled step, ms | swap used during decode, max | swap-out 10 s during decode, max |',
       '|---|---|---:|---:|---:|']
for n in order:
    rs = [r for r in st_rows if r['load'] == n and r['kind'] == 'decode' and r['swap_used_mib_max']]
    md.append(f'| `{n}` | {arm_of[n]} | {pooled(n, ("decode",)):.2f} | '
              f'{max(float(r["swap_used_mib_max"]) for r in rs):.0f} | '
              f'{max(float(r["swapout_10s_mib_max"]) for r in rs):.0f} |' if rs else f'| `{n}` | {arm_of[n]} | — | — | — |')
with open(os.path.join(DST, 'classes_step.tsv'), 'w', newline='') as f:
    wr = csv.DictWriter(f, fieldnames=list(cls_rows[0].keys()), delimiter='\t')
    wr.writeheader()
    wr.writerows(cls_rows)
open(os.path.join(DST, 'lane.md'), 'w').write('\n'.join(md) + '\n')
print(os.path.join(DST, 'lane.md'))
