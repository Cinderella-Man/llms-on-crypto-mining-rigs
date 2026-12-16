#!/usr/bin/env python3
"""R269: prompt reading by the size of each request's new tokens, per run of the agent check, classed arm against base.

    python3 -I prompt_buckets.py TURNS_CSV ARM_RUNS BASE_RUNS > prompt_buckets.tsv
    e.g. python3 -I prompt_buckets.py res/turns.csv new,new2 ref,ref2

TURNS_CSV is the agent check's res/turns.csv (one row per request: arm, prompt_n new tokens, prompt_ms). A run's prompt
tok/s over a session depends on the mix of request sizes it happened to read (the model samples at temperature 1.0, so
the runs take other paths and read other prompts): a 30-token request reads at a few tens of tokens a second, a
1,400-token one at about 200. This table holds the size fixed: per bucket of new tokens, each run's requests, tokens,
seconds and ms a token, and the arm's class against the base on ms a token by the release check's rule (the spread is
the larger of the two arms' max minus min; better lower). The last line per run is every request, as the report's
prompt tok/s. Standard library only.
"""
import csv
import sys

turns, arm, base = sys.argv[1], sys.argv[2].split(','), sys.argv[3].split(',')
runs = arm + base
B = [(1, 64), (65, 600), (601, 1400), (1401, 4096), (4097, 10 ** 9)]
agg = {}
for r in csv.DictReader(open(turns)):
    if r['arm'] not in runs or not r.get('prompt_ms') or not r.get('prompt_n'):
        continue
    n, ms = int(r['prompt_n']), float(r['prompt_ms'])
    if n <= 0:
        continue
    for lo, hi in B + [(1, 10 ** 9)]:
        if lo <= n <= hi:
            k = (r['arm'], lo, hi)
            c = agg.setdefault(k, [0, 0, 0.0])
            c[0] += 1; c[1] += n; c[2] += ms
print('bucket_new_tokens\trun\trequests\ttokens\tprompt_s\tms_a_token\ttok_s')
cls = []
for lo, hi in B + [(1, 10 ** 9)]:
    name = 'all' if (lo, hi) == (1, 10 ** 9) else (f'{lo}-{hi}' if hi < 10 ** 9 else f'{lo}+')
    mst = {}
    for run in runs:
        c = agg.get((run, lo, hi))
        if not c:
            continue
        mst[run] = c[2] / c[1]
        print(f'{name}\t{run}\t{c[0]}\t{c[1]}\t{c[2] / 1000:.2f}\t{mst[run]:.3f}\t{1000 / mst[run]:.1f}')
    a, b = [mst[x] for x in arm if x in mst], [mst[x] for x in base if x in mst]
    if len(a) == len(arm) and len(b) == len(base):
        am, bm = sum(a) / len(a), sum(b) / len(b)
        sp = max(max(a) - min(a), max(b) - min(b))
        d = am - bm
        k = 'negligible' if abs(d) <= sp + 1e-9 else ('gain' if d < 0 else 'loss')
        cls.append(f'# {name}: {"+".join(arm)} {" ".join(f"{x:.3f}" for x in a)} against {"+".join(base)} '
                   f'{" ".join(f"{x:.3f}" for x in b)} ms a token, diff {d:+.3f} ({d / bm * 100:+.1f} %), spread {sp:.3f}, {k}')
print('\n'.join(cls))
