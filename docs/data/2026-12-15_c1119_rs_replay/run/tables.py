#!/usr/bin/env python3
"""C1119: the tables of docs/data/2026-12-15_c1119_rs_replay/ from run.sh's work folder (copied back).

Usage: python3 -I tables.py <work folder> <output folder>

Reads (each where present):
  cpu/ctest.log, cpu/mut-*.ctest.log, pass1/*.ctest.log   ctest -V of test-llama-context (43:, unset) and
                                                          test-llama-context-rs-replay (44:, LLAMA_RS_REPLAY=1)
  ctx/{off,on}-realloc{1,0}.log                           test-llama-context's recurrent cases on a card
  ops/<arm>.log, ops/ncu-<build>.csv                      test-backend-ops and Nsight Compute's kernel list
  load/<arm>/{load.txt,mem.csv,mem-after.csv,reply-*.json}
Writes:
  ctx_cases.tsv     every case's passed, skipped and failed models per run
  ctx_failed.tsv    the models each run failed, case by case
  ops.tsv           each arm's summary line and its OK and FAIL cases
  ops_replay_cases.tsv  each replay GATED_DELTA_NET_STATE_ROWS case's verdict per arm
  ncu.tsv           kernels launched by one replay case, per build
  replies.tsv       each load's two greedy replies: tokens, drafted and accepted, first difference against the head
  memory.tsv        MiB per card after each load and after its requests
"""
import csv
import json
import os
import re
import sys

W, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def lines(path):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return [ANSI.sub("", l.rstrip("\n")) for l in f]
    except FileNotFoundError:
        return []


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


# --------------------------------------------------------------------------------------------- test-llama-context
def ctx_runs():
    """(run name, switch, lines of that test's output without the ctest prefix)"""
    runs = []
    cpu = [("cpu", os.path.join(W, "cpu", "ctest.log"))]
    for f in sorted(os.listdir(os.path.join(W, "cpu"))) if os.path.isdir(os.path.join(W, "cpu")) else []:
        m = re.match(r"(mut-[a-z]+)\.ctest\.log$", f)
        if m:
            cpu.append(("cpu " + m.group(1), os.path.join(W, "cpu", f)))
    for f in sorted(os.listdir(os.path.join(W, "pass1"))) if os.path.isdir(os.path.join(W, "pass1")) else []:
        m = re.match(r"((mut-[a-z]+)\.)?ctest\.log$", f)
        if m:
            cpu.append(("cpu pass 1" + (" " + m.group(2) if m.group(2) else ""), os.path.join(W, "pass1", f)))
    for name, path in cpu:
        ls = lines(path)
        # ctest's result lines name each test number: test-llama-context (unset) and -rs-replay (LLAMA_RS_REPLAY=1)
        ids = {}
        for l in ls:
            m = re.match(r"^(\d+)/\d+ Test +#(\d+): (test-llama-context(-rs-replay)?) ", l)
            if m:
                ids[m.group(2)] = m.group(3)
        for i, test in ids.items():
            body = [l[len(i) + 2:] for l in ls if l.startswith(i + ": ")]
            runs.append((name, "on" if test.endswith("rs-replay") else "unset", body))
    for arm, sw in (("off", "unset"), ("on", "on")):
        for r in ("1", "0"):
            ls = lines(os.path.join(W, "ctx", "%s-realloc%s.log" % (arm, r)))
            if ls:
                runs.append(("card, GGML_SCHED_DEBUG_REALLOC=" + r, sw, ls))
    return runs


case_rows, failed_rows = [], []
for name, sw, body in ctx_runs():
    for l in body:
        m = re.search(r"I main: (\S+) +(\d+) passed, (\d+) skipped, (\d+) failed \(of (\d+)\)", l)
        if m and m.group(1) != "models:":
            case_rows.append([name, sw, m.group(1), m.group(2), m.group(3), m.group(4), m.group(5)])
        m = re.search(r"I main: models: (\d+) passed, (\d+) failed \(of (\d+)\)", l)
        if m:
            case_rows.append([name, sw, "(all cases)", m.group(1), "", m.group(2), m.group(3)])
    header = None
    for l in body:
        t = l.split()
        if t and t[0] == "Model" and "baseline" in t:
            header = t[1:]
            continue
        if header and t and t[0].endswith(".gguf") and len(t) == len(header) + 1:
            for case, v in zip(header, t[1:]):
                if v == "FAIL":
                    failed_rows.append([name, sw, case, t[0]])
write("ctx_cases.tsv", ["run", "LLAMA_RS_REPLAY", "case", "passed", "skipped", "failed", "models"], case_rows)
write("ctx_failed.tsv", ["run", "LLAMA_RS_REPLAY", "case", "model"], failed_rows)

# --------------------------------------------------------------------------------------------- test-backend-ops
ops_rows = []
verdicts = {}
arms = []
for arm in ("head", "head-nofuse", "base"):
    ls = lines(os.path.join(W, "ops", arm + ".log"))
    if not ls:
        continue
    arms.append(arm)
    summary = next((l.strip() for l in reversed(ls) if re.match(r"^\s*\d+/\d+ tests passed", l)), "no summary")
    n_ok = sum(1 for l in ls if re.search(r"\): OK$", l))
    n_fail = sum(1 for l in ls if re.search(r"\): FAIL", l))
    ops_rows.append([arm, summary, n_ok, n_fail])
    for l in ls:
        m = re.match(r"^\s*(GATED_DELTA_NET_STATE_ROWS\((head_count=[^)]*n_pend=[^)]*)\)): (.*)$", l)
        if m:
            verdicts.setdefault(m.group(2), {})[arm] = m.group(3).strip()
write("ops.tsv", ["arm", "summary", "cases OK", "cases FAIL"], ops_rows)
write("ops_replay_cases.tsv", ["case"] + arms, [[c] + [verdicts[c].get(a, "") for a in arms] for c in verdicts])

ncu_rows = []
for b in ("head", "head-nofuse"):
    ls = lines(os.path.join(W, "ops", "ncu-" + b + ".csv"))
    rows = [l for l in ls if re.match(r'^"\d+"', l)]
    names = {}
    for f in csv.reader(rows):
        # column 4 is "Kernel Name": without its return type, template arguments and parameters
        k = re.sub(r"[<(].*$", "", re.sub(r"^void ", "", f[4]))
        names[k] = names.get(k, 0) + 1
    for k, n in sorted(names.items()):
        ncu_rows.append([b, k, n])
write("ncu.tsv", ["build", "kernel", "launches"], ncu_rows)

# --------------------------------------------------------------------------------------------- Flash-Next loads
def reply(path):
    try:
        d = json.load(open(path))
    except Exception:
        return None
    t = d.get("timings", {})
    return d.get("tokens"), d.get("content", ""), t.get("draft_n"), t.get("draft_n_accepted")


rep_rows, mem_rows = [], []
load_dir = os.path.join(W, "load")
labels = [a for a in ("head", "head-replay", "base", "base-replay") if os.path.isdir(os.path.join(load_dir, a))]
for a in labels:
    d = os.path.join(load_dir, a)
    up = " ".join(lines(os.path.join(d, "load.txt")))
    for p in ("code", "prose"):
        r = reply(os.path.join(d, "reply-%s.json" % p))
        ref = reply(os.path.join(load_dir, "head", "reply-%s.json" % p))
        if r is None or r[0] is None:
            rep_rows.append([a, p, up, "", "", "", "missing"])
            continue
        if ref is None or ref[0] is None:
            cmp = "no head reply"
        elif r[0] == ref[0]:
            cmp = "the same token ids as head"
        else:
            n = next((i for i, (x, y) in enumerate(zip(r[0], ref[0])) if x != y), min(len(r[0]), len(ref[0])))
            cmp = "first difference from head at token %d" % n
        rep_rows.append([a, p, up, len(r[0]), r[2], r[3], cmp])
    for when, f in (("after the load", "mem.csv"), ("after the requests", "mem-after.csv")):
        for l in lines(os.path.join(d, f)):
            c = [x.strip() for x in l.split(",")]
            if len(c) == 3:
                mem_rows.append([a, when, c[0], c[1], c[2]])
write("replies.tsv", ["arm", "request", "load", "tokens", "drafted", "accepted", "against head"], rep_rows)
write("memory.tsv", ["arm", "when", "card", "MiB used", "MiB total"], mem_rows)
print("wrote", ", ".join(sorted(os.listdir(OUT))))
