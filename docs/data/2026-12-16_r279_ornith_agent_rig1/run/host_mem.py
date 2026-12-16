#!/usr/bin/env python3
"""R279 (Q2003): the rig host's memory per run of the agent check, from the harness's meminfo log.

    python3 -I host_mem.py MEMINFO_LOG RUN=CONSOLE ... > host_mem.tsv

MEMINFO_LOG is the agent check's rig/meminfo.log ("<epoch> <MemAvailable kB> <swap used kB>" every 2 s, the whole
run). CONSOLE is the run's console (OUT/agent-RUN.console), whose lines "HH:MM:SS starting RUN on the rig" (the server
started), "HH:MM:SS client reaches RUN through the relay" (loaded and answering) and "HH:MM:SS client arm RUN done"
bound the run, in the same local time as the rig's clock. Per run: MemAvailable and swap used at the server's start,
after the load, the lowest MemAvailable and the highest swap over the load and over the tasks, in MiB. Prints a TSV.
Standard library only.
"""
import re
import sys
import time


def sod(hms):
    h, m, s = map(int, hms.split(":"))
    return h * 3600 + m * 60 + s


def marks(console, run):
    out = {}
    pats = {"start": rf"(\d\d:\d\d:\d\d) starting {run} on the rig",
            "loaded": rf"(\d\d:\d\d:\d\d) client reaches {run} through the relay",
            "end": rf"(\d\d:\d\d:\d\d) client arm {run} done"}
    for ln in open(console, errors="replace"):
        for k, p in pats.items():
            m = re.match(p, ln)
            if m:
                out[k] = sod(m.group(1))
    return out


rows = []
for ln in open(sys.argv[1]):
    p = ln.split()
    if len(p) == 3 and all(x.isdigit() for x in p):
        t = time.localtime(int(p[0]))
        rows.append((t.tm_hour * 3600 + t.tm_min * 60 + t.tm_sec, int(p[1]) / 1024, int(p[2]) / 1024))

print("run\tavail_at_start_mib\tswap_at_start_mib\tavail_after_load_mib\tswap_after_load_mib\t"
      "lowest_avail_load_mib\thighest_swap_load_mib\tlowest_avail_tasks_mib\thighest_swap_tasks_mib")
for a in sys.argv[2:]:
    run, console = a.split("=", 1)
    m = marks(console, run)
    if not {"start", "loaded", "end"} <= m.keys():
        print(f"{run}\t" + "\t".join(["nan"] * 8))
        continue
    load = [r for r in rows if m["start"] <= r[0] <= m["loaded"]]
    tasks = [r for r in rows if m["loaded"] <= r[0] <= m["end"]]
    if not load or not tasks:
        print(f"{run}\t" + "\t".join(["nan"] * 8))
        continue
    print(f"{run}\t{load[0][1]:.0f}\t{load[0][2]:.0f}\t{tasks[0][1]:.0f}\t{tasks[0][2]:.0f}\t"
          f"{min(r[1] for r in load):.0f}\t{max(r[2] for r in load):.0f}\t"
          f"{min(r[1] for r in tasks):.0f}\t{max(r[2] for r in tasks):.0f}")
