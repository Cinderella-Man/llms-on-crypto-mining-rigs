#!/usr/bin/env python3
"""lane_steps.py: R271's (Q2012) step and reply tables from one deep-lane run (r271_lane.sh), standard library only.

    python3 -I lane_steps.py OUT [--pairs rows:ref,kp0:ref] > steps.md

OUT is a collected deep-lane folder (requests.csv, loads.tsv). Per depth and pass of the timed decode requests:
  - each load's step: the server's generation time over its steps, gen_ms / (gen_n - draft_accepted), since a step
    gives one token plus its accepted drafts (with the draft off every token is a step);
  - each load's tokens a step, drafted and accepted counts, and the md5 of its greedy token ids;
  - per pair ARM:BASE the means' difference, the spread (the larger of the two arms' max minus min) and the class by
    the deep lane's rule: gain when the arm is faster by more than the spread, loss when slower by more, negligible
    otherwise.
Then the replies: per depth and pass, which loads wrote which token ids (one letter per distinct md5, in order of
first appearance). Writes the values to OUT/steps.tsv too (depth, pass, load, arm, step_ms, tokens_per_step, draft_n,
draft_accepted, ids_md5).
"""
import argparse, collections, csv, os

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--pairs", default="rows:ref,kp0:ref")
a = ap.parse_args()

loads = list(csv.DictReader(open(os.path.join(a.out, "loads.tsv")), delimiter="\t"))
timed = {}
for r in loads:  # the last line of a load wins (a resumed run appends)
    timed[r["load"]] = r
order = [r["load"] for r in loads if r["load"] in timed]
order = list(dict.fromkeys(order))
arm_of = {l: timed[l]["arm"] for l in order}
is_timed = {l: timed[l].get("timed") == "1" for l in order}

rows = [r for r in csv.DictReader(open(os.path.join(a.out, "requests.csv")))
        if r["kind"] == "decode" and is_timed.get(r["load"]) and r.get("valid", "1") == "1"]
val = {}
for r in rows:
    gen_n, acc = int(r["gen_n"]), int(r["draft_accepted"] or 0)
    steps = gen_n - acc
    val[(int(r["depth"]), int(r["pass"]), r["load"])] = dict(
        step=float(r["gen_ms"]) / steps, tps=gen_n / steps, draft_n=int(r["draft_n"] or 0), acc=acc, ids=r["ids_md5"])
keys = sorted({(d, p) for d, p, _ in val})
arms = list(dict.fromkeys(arm_of[l] for l in order if is_timed[l]))
loads_of = {arm: [l for l in order if is_timed[l] and arm_of[l] == arm] for arm in arms}
pairs = [tuple(x.split(":")) for x in a.pairs.split(",")]

with open(os.path.join(a.out, "steps.tsv"), "w") as f:
    f.write("depth\tpass\tload\tarm\tstep_ms\ttokens_per_step\tdraft_n\tdraft_accepted\tids_md5\n")
    for d, p in keys:
        for l in order:
            v = val.get((d, p, l))
            if v:
                f.write(f"{d}\t{p}\t{l}\t{arm_of[l]}\t{v['step']:.2f}\t{v['tps']:.3f}\t{v['draft_n']}\t{v['acc']}\t{v['ids']}\n")

print("## The step, ms (each load by value)\n")
print("| depth | pass | " + " | ".join(f"{arm} ({', '.join(loads_of[arm])})" for arm in arms) + " |")
print("|---|---:|" + "---|" * len(arms))
for d, p in keys:
    cells = []
    for arm in arms:
        cells.append(", ".join(f"{val[(d, p, l)]['step']:.2f}" for l in loads_of[arm] if (d, p, l) in val))
    print(f"| {d:,} | {p} | " + " | ".join(cells) + " |")

print("\n## The arms against each other (means' difference, ms a step)\n")
print("| depth | pass | pair | difference | spread | class |")
print("|---|---:|---|---:|---:|---|")
for d, p in keys:
    for arm, base in pairs:
        x = [val[(d, p, l)]["step"] for l in loads_of.get(arm, []) if (d, p, l) in val]
        y = [val[(d, p, l)]["step"] for l in loads_of.get(base, []) if (d, p, l) in val]
        if not x or not y:
            continue
        diff = sum(x) / len(x) - sum(y) / len(y)
        spread = max(max(x) - min(x), max(y) - min(y))
        cls = "negligible" if abs(diff) <= spread else ("gain" if diff < 0 else "loss")
        print(f"| {d:,} | {p} | {arm} − {base} | {diff:+.2f} | {spread:.2f} | {cls} |")

print("\n## Tokens a step, drafted / accepted (each load by value)\n")
print("| depth | pass | " + " | ".join(arms) + " |")
print("|---|---:|" + "---|" * len(arms))
for d, p in keys:
    cells = []
    for arm in arms:
        cells.append(", ".join(f"{val[(d, p, l)]['tps']:.3f} ({val[(d, p, l)]['draft_n']}/{val[(d, p, l)]['acc']})"
                               for l in loads_of[arm] if (d, p, l) in val))
    print(f"| {d:,} | {p} | " + " | ".join(cells) + " |")

print("\n## The greedy token ids (one letter per distinct md5)\n")
print("| depth | pass | " + " | ".join(l for l in order if is_timed[l]) + " | md5s |")
print("|---|---:|" + "---|" * (len([l for l in order if is_timed[l]]) + 1))
for d, p in keys:
    letters = collections.OrderedDict()
    cells = []
    for l in order:
        if not is_timed[l]:
            continue
        v = val.get((d, p, l))
        if not v:
            cells.append("")
            continue
        letters.setdefault(v["ids"], chr(ord("A") + len(letters)))
        cells.append(letters[v["ids"]])
    print(f"| {d:,} | {p} | " + " | ".join(cells) + " | " + ", ".join(f"{c} `{m[:8]}`" for m, c in letters.items()) + " |")
