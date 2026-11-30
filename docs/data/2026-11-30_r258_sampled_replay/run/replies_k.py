#!/usr/bin/env python3
"""replies_k.py: each load's k-th request against the control load's k-th, for a deep lane run whose depths repeat
(R258, Q1937), where R69's replies.py would pair requests by depth.

    python3 -I replies_k.py OUT --control-load ca --loads ca,ta,sa,cb > replies.tsv

OUT is a deep lane's results folder run with KEEP_REPLY=1 (each load's <load>.jsonl holds every reply's token ids).
One line per request and load: k (the request's number in the load, from 0), kind, pass, depth, round (the depth's
place in DEPTHS: sampled requests use seed SEED + 1000 + round), the prompt's md5 (8 characters), the reply's token-id
md5 (8), the first token where the ids differ from the control load's k-th reply (empty when equal), the draft's
accepted of drafted tokens, and a group letter per distinct reply among the loads. Standard library only.
"""
import argparse
import json
import os

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('out')
ap.add_argument('--control-load', default='ca')
ap.add_argument('--loads', default='ca,ta,sa,cb')
A = ap.parse_args()
loads = A.loads.split(',')
R = {}
for ld in loads:
    rows = []
    with open(os.path.join(A.out, ld + '.jsonl')) as f:
        for line in f:
            r = json.loads(line)
            if r.get('kind') != 'meta':
                rows.append(r)
    rnd, last = -1, None
    for r in rows:  # a new round starts at each prime, or at the first decode after the warm-up at depth 0
        if r['kind'] == 'prime' or (r['kind'] == 'decode' and str(r['pass']) == '1' and last != 'prime'):
            rnd += 1
        r['round'] = max(rnd, 0) if r['kind'] != 'warmup' else ''
        last = r['kind']
    R[ld] = rows
n = min(len(v) for v in R.values())
print('k\tkind\tpass\tdepth\tround\tload\tprompt_md5\tids_md5\tfirst_diff_vs_control\tdraft\tgroup')
for k in range(n):
    ref = R[A.control_load][k]
    groups = {}
    for ld in loads:
        r = R[ld][k]
        if (r['kind'], str(r['pass']), r['depth']) != (ref['kind'], str(ref['pass']), ref['depth']):
            print(f'# k {k}: load {ld} has {r["kind"]}/{r["pass"]}/{r["depth"]}, the control {ref["kind"]}/{ref["pass"]}/{ref["depth"]}')
        a, b = ref.get('ids') or [], r.get('ids') or []
        fd = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if fd is None and len(a) != len(b):
            fd = min(len(a), len(b))
        g = groups.setdefault(r['ids_md5'], chr(ord('a') + len(groups)))
        print(f"{k}\t{r['kind']}\t{r['pass']}\t{r['depth']}\t{r['round']}\t{ld}\t{r['prompt_md5'][:8]}\t"
              f"{r['ids_md5'][:8]}\t{'' if fd is None else fd}\t{r['draft_accepted']}/{r['draft_n']}\t{g}")
