#!/usr/bin/env python3
"""R267 (Q1852): each card's memory per run of the agent check, from the harness's card log.

    python3 -I mem_cards.py CARDS_CSV RUN=CONSOLE ... > mem_cards.tsv

CARDS_CSV is the card log the agent check collects (rig/cards.csv: one row every 0.5 s, gN_used_mib per card; lines
starting with '#' and repeated headers are skipped). CONSOLE is the run's console (OUT/agent-RUN.console), whose lines
"HH:MM:SS client reaches RUN through the relay" (the server loaded and answering) and "HH:MM:SS client arm RUN done"
bound the run. Per run and card: the used MiB at the first sample after the server answered (after the load, before
the first task) and the highest used MiB until the run's end. The replay (LLAMA_RS_REPLAY=1) keeps no copy of the
recurrent state for each drafted token, so its cards should hold less after the load (C1119 measured about 100 MiB a
card less on three RTX 3090s). Prints a TSV. Standard library only.
"""
import csv
import re
import sys


def bounds(console, run):
    start = end = None
    for ln in open(console, errors="replace"):
        m = re.match(r"(\d\d:\d\d:\d\d) client reaches (\S+) through the relay", ln)
        if m and m.group(2) == run:
            start = m.group(1)
        m = re.match(r"(\d\d:\d\d:\d\d) client arm (\S+) done", ln)
        if m and m.group(2) == run:
            end = m.group(1)
    return start, end


def main(args):
    cards_csv, specs = args[0], [a.split("=", 1) for a in args[1:]]
    rows, header = [], None
    for ln in open(cards_csv, errors="replace"):
        if ln.startswith("#") or not ln.strip():
            continue
        if ln.startswith("epoch,"):
            header = ln.strip().split(",")
            continue
        if header:
            rows.append(dict(zip(header, next(csv.reader([ln])))))
    cards = sorted({int(k[1:].split("_")[0]) for k in rows[0] if re.fullmatch(r"g\d+_used_mib", k)})
    print("run\tcard\tafter_load_mib\tpeak_mib\tstart\tend\tsamples")
    for run, console in specs:
        s, e = bounds(console, run)
        sel = [r for r in rows if s and e and s <= r["time"][11:19] <= e]
        for g in cards:
            vals = [int(float(r[f"g{g}_used_mib"])) for r in sel if r.get(f"g{g}_used_mib", "") not in ("", "nan")]
            first = vals[0] if vals else ""
            peak = max(vals) if vals else ""
            print(f"{run}\t{g}\t{first}\t{peak}\t{s}\t{e}\t{len(vals)}")


if __name__ == "__main__":
    main(sys.argv[1:])
