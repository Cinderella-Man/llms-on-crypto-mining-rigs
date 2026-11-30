#!/usr/bin/env python3
"""Each card's busy share during llama-bench's timed generation runs, from run/tensor_host.sh's output (Q996 part b).

For every arm and generation test: the speed llama-bench reports, the token time it implies, and from the card log
(nvidia-smi once a second: utilization.gpu, the share of the last sample period in which a kernel ran on the card)
each card's mean utilization over the test's timed runs: from the first "generation run 1/R" progress line plus one
second (a sample covers the second before it) to the line llama-bench prints when the test ends. Warm-up and model
load are outside the window.

  layer split:  cards run one after another, so the sum of the cards' shares is the token's GPU time, the rest is the
                host and the hops between cards;
  tensor split: cards run together, so the busiest card's share is its busy time a token; NCCL's all-reduce kernels
                count as busy while they wait for the other cards.

nvidia-smi's time stamps are the rig's local time; the offset to epoch time is taken from the arm's start stamp
(<arm>.t0, written as the logger starts), rounded to a quarter hour.

An arm run without the card log (CARDLOG=0) gets its speeds and empty card columns.

  python3 -I host_share.py <out folder> [arm ...] > host_share.tsv
"""
import calendar
import os
import re
import sys
import time

ROW = re.compile(r'^(\d+\.\d+) \|.*\|\s*(tg\d+)\s*\|\s*([\d.]+) ± ([\d.]+)\s*\|\s*$')
GEN = re.compile(r'^(\d+\.\d+) llama-bench: benchmark (\d+)/(\d+): generation run 1/(\d+)')


def naive_epoch(s):
    s = s.strip()
    base, _, frac = s.partition('.')
    return calendar.timegm(time.strptime(base, '%Y/%m/%d %H:%M:%S')) + float('0.' + (frac or '0'))


def arm_rows(out, arm):
    rows, starts = [], {}
    with open(os.path.join(out, arm + '.md'), encoding='utf-8') as f:
        for line in f:
            m = ROW.match(line.rstrip('\n'))
            if m:
                rows.append((float(m.group(1)), m.group(2), float(m.group(3)), float(m.group(4))))
    with open(os.path.join(out, arm + '.err'), encoding='utf-8', errors='replace') as f:
        for line in f:
            m = GEN.match(line)
            if m:
                starts[int(m.group(2))] = float(m.group(1))
    with open(os.path.join(out, arm + '.t0'), encoding='utf-8') as f:
        t0 = float(f.read().strip())
    samples = []
    csv_path = os.path.join(out, arm + '.gpu.csv')
    with open(csv_path if os.path.exists(csv_path) else os.devnull, encoding='utf-8') as f:
        for line in f:
            p = [x.strip() for x in line.split(',')]
            if len(p) < 6 or not p[1].isdigit():
                continue
            try:
                samples.append((naive_epoch(p[0]), int(p[1]), float(p[2].split()[0]), float(p[3].split()[0])))
            except ValueError:
                continue
    off = round((t0 - samples[0][0]) / 900.0) * 900.0 if samples else 0.0
    samples = [(t + off, g, u, m) for t, g, u, m in samples]
    out_rows = []
    for k, (t_end, test, tps, sd) in enumerate(rows, start=1):
        if k not in starts:
            continue
        lo, hi = starts[k] + 1.0, t_end
        util, n = {}, {}
        for t, g, u, _ in samples:
            if lo <= t <= hi:
                util[g] = util.get(g, 0.0) + u
                n[g] = n.get(g, 0) + 1
        cards = sorted(util)
        mean = [util[g] / n[g] for g in cards]
        out_rows.append((arm, test, tps, sd, hi - starts[k], min(n.values()) if n else 0, cards, mean))
    return out_rows


def main():
    out = sys.argv[1]
    arms = sys.argv[2:] or ['layer', 'tensor', 'tensorng', 'layerng']
    ncard = 9
    head = ['arm', 'test', 'tok_s', 'sd', 'token_ms', 'window_s', 'samples_per_card']
    head += ['util_c%d' % g for g in range(ncard)]
    head += ['util_sum', 'util_max', 'busiest_card', 'busiest_busy_ms', 'busiest_idle_ms', 'sum_busy_ms']
    print('\t'.join(head))
    for arm in arms:
        if not os.path.exists(os.path.join(out, arm + '.md')):
            continue
        for a, test, tps, sd, win, ns, cards, mean in arm_rows(out, arm):
            tok_ms = 1000.0 / tps
            row = [a, test, '%.2f' % tps, '%.2f' % sd, '%.2f' % tok_ms, '%.1f' % win, str(ns)]
            if not mean:  # an arm run without the card log (CARDLOG=0)
                print('\t'.join(row + [''] * (ncard + 6)))
                continue
            by = dict(zip(cards, mean))
            umax = max(mean)
            busiest = cards[mean.index(umax)]
            usum = sum(mean)
            row += ['%.1f' % by[g] if g in by else '' for g in range(ncard)]
            row += ['%.1f' % usum, '%.1f' % umax, str(busiest), '%.2f' % (umax / 100 * tok_ms),
                    '%.2f' % ((1 - umax / 100) * tok_ms), '%.2f' % (usum / 100 * tok_ms)]
            print('\t'.join(row))


if __name__ == '__main__':
    main()
