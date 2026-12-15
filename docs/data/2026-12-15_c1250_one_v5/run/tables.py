#!/usr/bin/env python3
"""C1250 (from upstream-b12723's): the data folder's tables from a copy of run.sh's work folder (standard library only).

Usage: python3 -I tables.py <copy of the work folder> <output folder>
The work folder is the first run's (the landing commit d94081066: card steps, machine code), with the final tip's run
(357ead6d8, the ctest fix: CPU steps, its build compared with the first, Flash-Next's load) in final/. The CPU checks,
the warnings and the tarball are the final tip's; the card checks the first build's, whose programs the final build's
are but for the commit id (bin_compare.tsv, final/sass-first-*).
Reads: rig/md5.txt, rig/bin-md5-{base,head}.txt, checks/{rig,cpu}-warnings-*.txt, checks/archs/*.log, checks/ctest.tsv,
cpu/summary.tsv, cpu/{base,land}/hand/*.log, gpupipe/summary.tsv, load/<model>-<build>/, bops/summary.tsv, bops/*.log,
bops/ops-*.tsv, the kept record's steps ({replay,record,replay2}/bops/: summary.txt, *-replay-*.tsv), the machine-code
comparisons (sass-test-backend-ops/ and sass-llama-server/sass_compare.tsv) and the own step (own/rc.txt, own/*.log,
load/flashnext-own-*/).
Writes: checks.tsv, ctest.tsv, hand.tsv, pipe.tsv, gpu_pipe.tsv, replies.tsv, bops.tsv, ops_cases.tsv, replays.tsv,
replay_cases.tsv, logits.tsv, sass_compare.tsv, own.tsv, loop_slots.tsv, bin_compare.tsv, sass_norm.tsv,
ctx_lock.tsv, binaries.tsv.
"""
import csv
import json
import os
import re
import sys

W, OUT = sys.argv[1], sys.argv[2]
BASE, HEAD = "base caf27fdae", "head 357ead6d8 (card steps: d94081066)"


def rd(*p):
    path = os.path.join(W, *p)
    return open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else ""


def lines(*p):
    return [l for l in rd(*p).splitlines() if l.strip()]


def tsv(*p):
    return [l.split("\t") for l in lines(*p)]


def write(name, header, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)
    print(f"{name}: {len(rows)} rows")


checks = []

# rig build and warnings
md5 = lines("final", "rig", "md5.txt")
md5_first = lines("rig", "md5.txt")
checks.append(["first rig build (TESTS=1), the nine merges", "-", md5_first[0].split()[1] if md5_first else "-",
               "OK" if md5_first else "FAIL", f"md5 {md5_first[0].split()[0]}, {md5_first[1]}" if len(md5_first) > 1 else "no tarball"])
checks.append(["rig build (TESTS=1)", "-", md5[0].split()[1] if md5 else "-", "OK" if md5 else "FAIL",
               f"md5 {md5[0].split()[0]}, {md5[1]}" if len(md5) > 1 else "no tarball"])
rb, rh = set(lines("final", "checks", "rig-warnings-base.txt")), set(lines("final", "checks", "rig-warnings-head.txt"))
checks.append(["rig build warnings", str(len(rb)), str(len(rh)), "OK" if not rh - rb else "NEW",
               f"only in head: {len(rh - rb)}; only in base: {len(rb - rh)}" + ("; " + " | ".join(sorted(rh - rb))[:600] if rh - rb else "")])
def cmake_ln(ls):
    return {re.sub(r"(\.cmake):\d+", r"\1", l) for l in ls}
cb, ch = cmake_ln(lines("final", "checks", "cpu-warnings-base.txt")), cmake_ln(lines("final", "checks", "cpu-warnings-head.txt"))
checks.append(["CPU build warnings", str(len(cb)), str(len(ch)), "OK" if not ch - cb else "NEW",
               f"only in head: {len(ch - cb)}; only in base: {len(cb - ch)}" + ("; " + " | ".join(sorted(ch - cb))[:600] if ch - cb else "")])

# rig builds' logits files: unset, and with the node-order switches
n_files = rd("final", "checks", "archs", "n_files.txt").strip() or "?"
lg = []
for arm, what in (("head-compare", "every switch unset"), ("head-order", "GGML_CUDA_GDN_FLOOR=1 GGML_CUDA_GDN_AB=1 GGML_CUDA_HC_FUSED=1")):
    log = rd("final", "checks", "archs", f"{arm}.log")
    compared = [l for l in log.splitlines() if "logits against" in l]
    differ = [l for l in compared if ", 0 of " not in l]
    s = (re.search(r"^Summary.*$", log, re.M) or [""])[0]
    checks.append([f"test-llama-archs -b CPU -s 1, rig builds' logits files, head ({what}) against base", f"{n_files} written",
                   f"{len(compared)} compared", "SAME" if compared and not differ else "DIFFERENT", f"differ: {len(differ)}; {s}"])
    for l in differ:
        m = re.match(r"(\S+): logits against \S+: nmse (\S+), max abs diff (\S+), (\d+) of (\d+) differ", l)
        if m:
            lg.append([f"rig builds, head ({what}) against base", m.group(1), m.group(2), m.group(3), f"{m.group(4)} of {m.group(5)}"])
for k in ("head-plain", "base-write"):
    s = (re.search(r"^Summary.*$", rd("final", "checks", "archs", f"{k}.log"), re.M) or [""])[0]
    checks.append([f"test-llama-archs -b CPU -s 1, {k}", "-", "-", "-", s])

# CPU trees (cpu_tests.sh's summary)
summary = tsv("final", "cpu", "summary.tsv")[1:]
by = {}
for r in summary:
    if len(r) >= 3:
        by[(r[0], r[1])] = r
for c in ("build", "archs files", "ident vs base"):
    b, h = by.get(("base", c)), by.get(("land", c))
    checks.append([f"CPU tree: {c}", b[2] if b else "-", h[2] if h else "-", h[2] if h else "-",
                   (h[3] if h and len(h) > 3 else "").strip()])
idt = by.get(("land", "ident vs base"))
if idt:
    for a_ in (re.search(r"differ: ([^;]*);", idt[3]) or [None, ""])[1].split():
        if a_ != "none":
            lg.append(["CPU trees, head against base", a_, "-", "-", "differ"])
write("logits.tsv", ["comparison", "architecture", "nmse", "max abs diff", "logits differing"], lg)

ct = tsv("final", "checks", "ctest.tsv")
diffs = [r for r in ct if len(r) == 3 and r[1] != r[2]]
checks.append(["ctest, test by test", f"{sum(1 for r in ct if r[1] != '-')} tests, {sum(1 for r in ct if r[1] == 'Passed')} pass",
               f"{sum(1 for r in ct if r[2] != '-')} tests, {sum(1 for r in ct if r[2] == 'Passed')} pass",
               "SAME but named" if diffs else "SAME", "; ".join(f"{r[0]}: {r[1]} -> {r[2]}" for r in diffs)])
write("ctest.tsv", ["test", BASE, HEAD], ct)

# the hand-run logs: compare_hand.py's table (docs/data/2026-11-05_c565_ladder4fix/run/) from the final run's compare step
hand = tsv("final", "checks", "hand.tsv")
write("hand.tsv", hand[0] if hand else ["item", "kind", "a", "b", "verdict", "detail"], hand[1:])
hd = [r for r in hand[1:] if len(r) >= 5 and r[4] != "same"]
hb = [r for r in summary if r[1].startswith("hand ")]
hv = {(r[0], r[1]): r[2] for r in hb}
hand_names = sorted({r[1] for r in hb})
checks.append(["hand-run tests, verdicts", f"{sum(1 for n in hand_names if hv.get(('base', n)) == 'OK')} of {len(hand_names)} OK",
               f"{sum(1 for n in hand_names if hv.get(('land', n)) == 'OK')} of {len(hand_names)} OK",
               "SAME" if all(hv.get(('base', n)) == hv.get(('land', n)) for n in hand_names) else "DIFFERENT", ""])
checks.append(["hand-run tests, logs and models (hand.tsv)", f"{len(hand) - 1} comparisons", f"{len(hand) - 1 - len(hd)} the same",
               "SAME but named" if hd else "SAME", "; ".join(f"{r[0]} {r[1]}: {r[5] if len(r) > 5 else r[4]}"[:300] for r in hd)])

pipe = [[r[0], r[1].replace("pipe ", "", 1), r[2], (r[3] if len(r) > 3 else "").strip()] for r in summary if r[1].startswith("pipe ")]
pipe.sort(key=lambda r: (r[1], r[0] != "base"))
write("pipe.tsv", ["tree", "architecture and arm", "verdict", "detail"], pipe)
pb = [r for r in pipe if r[0] == "base"]
ph = [r for r in pipe if r[0] == "land"]
vb, vh = {r[1]: r[2] for r in pb}, {r[1]: r[2] for r in ph}
checks.append([f"CPU pipe step (C935, C1010, C1020): {len(ph)} architecture-arm pairs",
               f"{sum(1 for r in pb if r[2] == 'OK')} of {len(pb)} OK", f"{sum(1 for r in ph if r[2] == 'OK')} of {len(ph)} OK",
               "SAME" if vb == vh and ph else "DIFFERENT",
               "; ".join(f"{k}: base {vb.get(k, '-')}, head {vh.get(k, '-')}" for k in sorted(set(vb) | set(vh)) if vb.get(k) != vh.get(k) or vh.get(k) != "OK")])

# card pipe step
gp = tsv("gpupipe", "summary.tsv")
if gp:
    rows = [r for r in gp[1:] if len(r) >= 6]
    keep = [r[:6] + [r[7] if len(r) > 7 else "", r[8] if len(r) > 8 else "", (r[6] if len(r) > 6 else "").strip()[:200]] for r in rows]
    write("gpu_pipe.tsv", ["build", "arm", "layout", "architecture", "check", "verdict", "plain tokens hash",
                           "plain logits hash", "detail"], keep)
    for t in ("base", "head"):
        tr = [r for r in rows if r[0] == t and r[5] in ("OK", "DIFFERS", "FAIL")]
        bad = sorted({f"{r[3]} {r[4]}" for r in tr if r[5] != "OK"})
        checks.append([f"card pipe step (C1009, C1019), {t}", "-", f"{sum(1 for r in tr if r[5] == 'OK')} of {len(tr)} OK",
                       "OK" if not bad else "DIFFERS", ("not OK: " + ", ".join(bad)) if bad else ""])
    hb_ = {(r[1], r[2], r[3], r[4]): (r[7] if len(r) > 7 else "", r[8] if len(r) > 8 else "") for r in rows if r[0] == "base"}
    hh_ = {(r[1], r[2], r[3], r[4]): (r[7] if len(r) > 7 else "", r[8] if len(r) > 8 else "") for r in rows if r[0] == "head"}
    both = [k for k in hb_ if k in hh_ and k[3] == "host" and hb_[k][0] not in ("", "-")]
    same = [k for k in both if hb_[k] == hh_[k]]
    checks.append(["card pipe step: plain decoding's hashes, head against base", "-", f"{len(same)} of {len(both)} the same",
                   "SAME" if both and len(same) == len(both) else "DIFFERENT", "; ".join("/".join(k) for k in both if k not in same)])

# release-file replies: head against base (switches unset), then Flash-Next's own arms against the head
NAMES = {"flashnext": "Swift Qwen3.8-Flash-Next Pascal Q2 GGUF", "flintq8": "Flint Pascal Q8 GGUF",
         "ornith": "Ornith-1.5-122B Pascal N2P GGUF"}
OWN_FN = {"own-replay": "LLAMA_RS_REPLAY=1", "own-la": "LLAMA_SPEC_LOOKAHEAD=1",
          "own-la-replay": "LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1",
          "own-gdn": "GGML_CUDA_GDN_FLOOR=2 GGML_CUDA_GDN_AB=2", "own-hc": "GGML_CUDA_HC_FUSED=2 GGML_CUDA_HC_FUSED_RW=4"}
rep_rows = []
def reply(m, b, p):
    try:
        j = json.loads(rd("load", f"{m}-{b}", f"reply-{p}.json"))
    except ValueError:
        j = {}
    t = j.get("timings", {})
    return j.get("tokens") or [], j.get("content", ""), (t.get("draft_n"), t.get("draft_n_accepted"))
def mem(m, b, f):
    return ";".join(l.replace(" ", "") for l in lines("load", f"{m}-{b}", f))
def metric(m, b, name):
    v = (re.search(rf"^{re.escape(name)}\s+(\S+)", rd("load", f"{m}-{b}", "metrics.txt"), re.M) or [None, "-"])[1]
    return v
for m in NAMES:
    builds = ["head", "base"] + (list(OWN_FN) if m == "flashnext" else [])
    got = {}
    for b in builds:
        d = os.path.join("load", f"{m}-{b}")
        if not os.path.isdir(os.path.join(W, d)):
            continue
        bin_md5 = (re.search(r"^([0-9a-f]{32})\s", rd(d, "command.txt"), re.M) or [None, "-"])[1]
        for p in ("code", "prose"):
            t, c, dr = reply(m, b, p)
            got[(b, p)] = (t, c, dr)
            rep_rows.append([m, b, OWN_FN.get(b, "every switch unset"), p, rd(d, "load.txt").strip(), str(len(t)), str(len(c)),
                             f"{dr[0]}/{dr[1]}" if dr[0] is not None else "-", mem(m, b, "mem.csv"), mem(m, b, "mem-after.csv"), bin_md5])
    ts = (re.search(r"-ts (\S+)", rd("load", f"{m}-head", "command.txt")) or [None, "?"])[1]
    for x, y in [("head", "base")] + [(o, "head") for o in OWN_FN if m == "flashnext"]:
        for p in ("code", "prose"):
            if (x, p) not in got or (y, p) not in got:
                continue
            a_, b_ = got[(x, p)], got[(y, p)]
            same = a_[0] == b_[0] and len(a_[0]) > 0
            n = next((i for i, (u, v) in enumerate(zip(a_[0], b_[0])) if u != v), min(len(a_[0]), len(b_[0])))
            ma = mem(m, x, "mem-after.csv") == mem(m, y, "mem-after.csv") and mem(m, x, "mem.csv") == mem(m, y, "mem.csv")
            what = "head against base, every switch unset" if x == "head" else f"head with {OWN_FN[x]} against head"
            checks.append([f"greedy reply, {NAMES[m]}, {p} (v5 preset, -ts {ts}), {what}",
                           f"{len(b_[0])} tokens", f"{len(a_[0])} tokens" if a_[0] else "no reply",
                           "SAME" if same else ("NO REPLY" if not a_[0] else "DIFFERENT"),
                           ("the same token ids" if same else f"first difference at token {n}") +
                           (f"; drafted/accepted {a_[2][0]}/{a_[2][1]} and {b_[2][0]}/{b_[2][1]}" if a_[2][0] is not None else "") +
                           ("; MiB per card the same after the load and after the requests" if ma else
                            f"; MiB after the requests {mem(m, x, 'mem-after.csv')} and {mem(m, y, 'mem-after.csv')}")])
write("replies.tsv", ["model", "build or arm", "switches", "request", "load", "tokens", "characters", "drafted/accepted",
                      "MiB per card after the load (card,used,total)", "after the requests", "llama-server md5"], rep_rows)

# card suite
bo = tsv("bops", "summary.tsv")
envs = {"mul_mat-p106": "P106_ENV", "mul_mat-p106-mt2": "P106_ENV GGML_CUDA_MMVQ_PASCAL_MT=2",
        "mul_mat-p106-j64": "P106_ENV GGML_CUDA_MMQ_J64_I64=2", "mul_mat_id-p106": "P106_ENV",
        "fa-plain": "none", "fa-forced": "GGML_CUDA_FATTN_TILE_PASCAL=2",
        "fa-all": "GGML_CUDA_FATTN_TILE_PASCAL=2 _LDS=1 _KDP=1 _MIN=1 GGML_CUDA_FATTN_DEC_PASCAL=4",
        "ops-head": "P106_ENV (head)", "ops-base": "P106_ENV (base)"}
brows = []
for r in bo[1:]:
    if len(r) < 7:
        continue
    fails = [l.strip()[:200] for l in rd("bops", f"{r[0]}.log").splitlines() if ": FAIL" in l and "Backend" not in l]
    brows.append([r[0], envs.get(r[0], "?"), r[1], r[2], r[3], r[4], r[5], r[6], " | ".join(fails[:5]) or "-"])
    checks.append([f"test-backend-ops {r[0]}", "-", r[2] or "-", "OK" if r[4] == "0" and r[1] == "0" else "FAIL",
                   f"settings: {envs.get(r[0], '?')}; FAIL lines {r[4]}; not supported {r[5]}; illegal access {r[6]}"])
write("bops.tsv", ["arm", "settings", "exit", "passed", "OK lines", "FAIL lines", "not supported", "illegal access",
                   "failing cases"], brows)
ops = []
per = {}
for r in tsv("bops", "ops-head-base.tsv"):
    if len(r) < 3:
        continue
    op = r[0].split("(")[0]
    c = per.setdefault(op, {"x": 0, "y": 0, "both": 0, "same": 0, "x OK": 0, "y OK": 0, "differ": []})
    if r[1] != "-":
        c["x"] += 1
        c["x OK"] += r[1] == "OK"
    if r[2] != "-":
        c["y"] += 1
        c["y OK"] += r[2] == "OK"
    if r[1] != "-" and r[2] != "-":
        c["both"] += 1
        if r[1] == r[2]:
            c["same"] += 1
        else:
            c["differ"].append(r[0][:160])
for op, c in sorted(per.items()):
    ops.append([op, str(c["x"]), str(c["x OK"]), str(c["y"]), str(c["y OK"]), str(c["both"]), str(c["same"]), " | ".join(c["differ"][:3]) or "-"])
tb = sum(c["both"] for c in per.values())
tsm = sum(c["same"] for c in per.values())
if per:
    checks.append(["test-backend-ops, the operators next to the merged changes (OPS_RE), head against base",
                   f"{sum(c['y'] for c in per.values())} cases, {sum(c['y OK'] for c in per.values())} OK",
                   f"{sum(c['x'] for c in per.values())} cases, {sum(c['x OK'] for c in per.values())} OK",
                   "SAME" if tb and tsm == tb else "DIFFERENT", f"{tb} cases on both sides, the same verdict {tsm}"])
write("ops_cases.tsv", ["operator", "cases (head)", "OK (head)", "cases (base)", "OK (base)", "cases on both", "same verdict",
                        "differing cases"], ops)

# the kept record (C1023): replays, the cpu-check, the new cases recorded, the replays again
steps = []
for d in ("replay", "record", "replay2"):
    cur = None
    for l in lines(d, "bops", "summary.txt"):
        m = re.match(r"^(\S+): (.*)$", l)
        if m and not l.startswith(" "):
            f = dict(re.findall(r"(OK|FAIL|NOREC|not supported|illegal) (\d+)", m.group(2)))
            passed = (re.search(r"(\d+/\d+ tests passed)", m.group(2)) or [None, "-"])[1]
            rc = (re.search(r"rc=(\d+)", m.group(2)) or [None, "-"])[1]
            sec = (re.search(r"; (\d+) s$", m.group(2)) or [None, "-"])[1]
            cur = [d, m.group(1), rc, passed, f.get("OK", "-"), f.get("FAIL", "-"), f.get("NOREC", "-"),
                   f.get("not supported", "-"), f.get("illegal", "-"), sec, ""]
            steps.append(cur)
        elif cur is not None and l.strip().startswith(("replay", "record")):
            l = re.sub(r"/(?:[^/\s:]+/)*bops-record/[^/\s:]+", "<record>", l.strip())
            cur[10] = (cur[10] + "; " if cur[10] else "") + l
write("replays.tsv", ["step", "run", "exit", "passed", "OK lines", "FAIL lines", "NOREC", "not supported", "illegal access",
                      "seconds", "record or replay line"], steps)
for r in steps:
    ok = r[2] == "0" and r[5] == "0" and r[8] == "0" and "FAIL" not in r[10]
    checks.append([f"kept record: {r[0]} {r[1]}", "-", r[3], "OK" if ok else "FAIL", f"NOREC {r[6]}; not supported {r[7]}; {r[10]}"])
cases = []
for share in ("mul_mat_id", "mul_mat"):
    d = "replay2" if os.path.exists(os.path.join(W, "replay2", "bops", f"{share}-replay-head.tsv")) else "replay"
    def per_case(tag):
        out = {}
        for l in lines(d, "bops", f"{share}-replay-{tag}.tsv"):
            c = l.split("\t")
            if len(c) >= 3:
                out[c[0]] = (c[1], c[2], "\t".join(c[3:]))
        return out
    h, b = per_case("head"), per_case("base")
    both = [k for k in h if k in b]
    same_v = sum(1 for k in both if h[k][1] == b[k][1])
    same_e = sum(1 for k in both if h[k][1:] == b[k][1:])
    only_h = [h[k][0] for k in h if k not in b]
    cases.append([share, d, str(len(b)), str(len(h)), str(len(both)), str(same_v), str(same_e), str(len(only_h)),
                  str(sum(1 for k in h if h[k][1] == "OK")), str(sum(1 for k in h if h[k][1] == "NOREC"))])
    checks.append([f"kept record, {share}: each case head against base ({d})", f"{len(b)} cases", f"{len(h)} cases",
                   "SAME" if both and same_e == len(both) else "DIFFERENT",
                   f"{len(both)} in both: verdict the same {same_v}, verdict and error the same {same_e}; only in head {len(only_h)}"])
write("replay_cases.tsv", ["share", "replay", "base cases", "head cases", "in both", "same verdict",
                           "same verdict and error", "only in head", "head OK", "head NOREC"], cases)

# machine code, kernel by kernel
sc_rows = []
for prog in ("test-backend-ops", "llama-server"):
    sc = tsv(f"sass-{prog}", "sass_compare.tsv")
    if not sc:
        continue
    for r in sc[1:]:
        sc_rows.append([prog] + r)
    tot = {}
    for r in sc[1:]:
        tot[r[1]] = tot.get(r[1], 0) + int(r[2])
    fam = {}
    for r in sc[1:]:
        if r[1] != "same bytes":
            fam.setdefault(r[0], []).append(f"{r[1]} {r[2]}")
    checks.append([f"{prog} machine code (cuobjdump -sass), kernel by kernel", "-", ", ".join(f"{k} {v}" for k, v in sorted(tot.items())),
                   "SAME but named", "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(fam.items()))])
if sc_rows:
    write("sass_compare.tsv", ["program"] + tsv("sass-test-backend-ops", "sass_compare.tsv")[0], sc_rows)

# the own step: each merged branch's check with its switch on, on the head
OWN = {
    "gdn-": ("C1119, C308", "test-backend-ops -o GATED_DELTA_NET,GATED_DELTA_NET_STATE_ROWS,GATED_DELTA_NET_CACHE_FUSION,GDN_AB,GATED_DELTA_NET_SNAP, P106 matrix-vector kernels forced"),
    "hc-": ("C21", "test-backend-ops -o HC_READ,HC_WRITE"),
    "graph-src-types-": ("C1157", "test-cuda-graph-src-types"),
    "ninth-": ("C1221", "GGML_TEST_NINTH=1 test-backend-ops -o MUL_MAT,MUL_MAT_ID -p '^ninth='"),
    "iqfus-": ("C1138", "test-backend-ops -o 'MUL_MAT_VEC_FUSION|MUL_MAT_ID_FUSION|MUL_MAT_ID_SHARED' -p 'type=(iq2_xxs|iq2_xs|iq2_s|iq1_m),', P106 matrix-vector kernels forced"),
    "iq-": ("C1189, C1179, C1138", "test-backend-ops -o MUL_MAT,MUL_MAT_ID -p 'type_a=(iq2_xxs|iq2_xs|iq2_s|iq1_m),', P106 matrix-vector kernels forced"),
    "models": ("C1119, C624", "test-llama-archs -b CPU -s 1 -o (the random models)"),
    "ctx-": ("C1119, C624", "test-llama-context --models <the random models> --test <the recurrent-state cases>"),
    "hop-": ("C1203, C1206", "test-hop-mailbox on the three cards"),
    "loop-": ("C1211", "test-llama-archs --loop-slots on the three cards"),
    "tp-": ("C1207", "test-llama-archs -a '^qwen35$' on the three cards"),
}
own = []
for l in lines("own", "rc.txt"):
    tag, rc = l.split(" rc=") if " rc=" in l else (l, "?")
    log = rd("own", f"{tag}.log")
    k = next((p for p in OWN if tag.startswith(p)), None)
    row, what = OWN.get(k, ("?", "?"))
    passed = (re.findall(r"(\d+/\d+ tests passed)", log) or ["-"])[-1]
    nfail = sum(1 for x in log.splitlines() if ": FAIL" in x and "Backend" not in x)
    summ = (re.findall(r"^(?:Summary.*|\d+ of \d+ evaluations right: \w+|.*\d+ checks, \d+ failed.*|.*main: models: .*|"
                       r".*\bPASS(?:ED)?\b.*|.*\bpassed\b.*)$", log, re.M) or ["-"])[-1].strip()[:200]
    summ = re.sub(r"^\d+\.\d+\.\d+\.\d+ [A-Z] ", "", summ)
    own.append([tag, row, what, rc, passed, str(nfail), summ])
write("own.tsv", ["arm", "row", "program", "exit", "tests passed", "FAIL lines", "last summary line"], own)
# test-llama-archs --loop-slots' placement table (C1211): each model, LLAMA_LOOP_SLOTS value, splits, copies, card changes
lp = []
for arm in ("loop-inkling-unset", "loop-fixture-unset"):
    for l in rd("own", f"{arm}.log").splitlines():
        c = [x.strip() for x in l.strip().strip("|").split("|")]
        if len(c) >= 7 and c[0] and not c[0].startswith("Model") and not set(c[0]) <= set("-:"):
            lp.append(["Inkling 2 Mini's shape (24,6,18,3,6)" if "inkling" in arm else "the small fixtures"] + c[:7])
write("loop_slots.tsv", ["fixtures", "model", "devices", "LLAMA_LOOP_SLOTS", "splits", "copies", "card changes", "logits against the first card alone"], lp)
for r in own:
    checks.append([f"own check {r[0]} ({r[1]})", "-", r[4] if r[4] != "-" else r[6], "rc=" + r[3], f"{r[2]}; FAIL lines {r[5]}; {r[6]}"])

# the final build against the first: bytes and functions, and the machine code
bc = tsv("final", "checks", "bin_compare.tsv")
if bc:
    write("bin_compare.tsv", bc[0], bc[1:])
    rows_ = [r for r in bc[1:] if len(r) >= 7]
    nb = sorted({r[3] for r in rows_})
    checks.append(["final build's programs against the first build's (bin_compare.sh)", f"{len(rows_)} programs",
                   f"{sum(1 for r in rows_ if r[6] == '0')} with no function changed",
                   "SAME but named" if all(r[6] == "0" for r in rows_) else "DIFFERENT",
                   f"bytes differing per program: {', '.join(nb)} (the commit id and the ELF build id)"])
for prog in ("test-backend-ops", "llama-server"):
    fs = tsv("final", f"sass-first-{prog}", "sass_compare.tsv")
    if fs:
        ft = {}
        for r in fs[1:]:
            ft[r[1]] = ft.get(r[1], 0) + int(r[2])
        checks.append([f"final build: {prog} machine code against the first build's, kernel by kernel", "-",
                       ", ".join(f"{k} {v}" for k, v in sorted(ft.items())), "SAME" if set(ft) == {"same bytes"} else "DIFFERENT", ""])
# the final tip's Flash-Next load (switches unset) against the base and against the first build's
for p in ("code", "prose"):
    def toks(*q):
        try:
            return json.loads(rd(*q)).get("tokens") or []
        except ValueError:
            return []
    fh, fb, first = toks("final", "load", "flashnext-head", f"reply-{p}.json"), toks("final", "load", "flashnext-base", f"reply-{p}.json"), toks("load", "flashnext-head", f"reply-{p}.json")
    mh = ";".join(lines("final", "load", "flashnext-head", "mem-after.csv")); mb = ";".join(lines("final", "load", "flashnext-base", "mem-after.csv"))
    checks.append([f"final build: greedy reply, Swift Qwen3.8-Flash-Next Pascal Q2 GGUF, {p}, against base and against the first build",
                   f"{len(fb)} tokens", f"{len(fh)} tokens", "SAME" if fh and fh == fb == first else "DIFFERENT",
                   ("the same token ids as both" if fh and fh == fb == first else "differ") + ("; MiB per card after the requests the same as the base's" if mh == mb and mh else "")])
# the differing kernels again, without addresses, label numbers and fatbin headers (sass_norm.sh), by kind
nrows = []
for prog in ("test-backend-ops", "llama-server"):
    nt = tsv(f"sass-norm-{prog}", "norm.tsv")
    kinds = {}
    for r in nt[1:]:
        if len(r) < 8:
            continue
        if r[6] == "0":
            k = "the same instructions (label numbers or a fatbin header moved)"
        else:
            k = "first difference: " + re.sub(r"0x[0-9a-f]+", "0x..", r[7])[:120] + f" ({r[2]} instructions)"
        kinds.setdefault(k, []).append(r[0])
    for k, names in sorted(kinds.items(), key=lambda x: -len(x[1])):
        nrows.append([prog, k, str(len(names)), names[0][:160]])
    ms = rd(f"sass-norm-{prog}", "multiset.txt")
    miss = sum(int(a) - int(c) for a, b, c in re.findall(r"base copies (\d+), head copies (\d+), base copies found in the head (\d+)", ms))
    names_ms = len(re.findall(r"base copies \d+, head copies", ms))
    nrows.append([prog, f"kernels compared as sets of copies (sass_multiset.py, {names_ms} names): base copies missing from the head", str(miss), "-"])
    checks.append([f"{prog}: the kernels sass_compare.py found differing, again without addresses, label numbers and fatbin headers",
                   "-", f"{sum(int(r[2]) for r in nrows if r[0] == prog and not r[1].startswith('kernels compared'))} kernels",
                   "SAME but named", "; ".join(f"{r[1]}: {r[2]}" for r in nrows if r[0] == prog)[:900]])
if nrows:
    write("sass_norm.tsv", ["program", "kind", "kernels", "example"], nrows)
# the two context tests side by side, before and after the fix
cl = []
for l in lines("ctxlock", "summary.txt"):
    m = re.match(r"^(\S+) \(ctest -j (\d+)\) rc=(\d+): (.*?); failed: ?(.*)$", l)
    if m:
        cl.append([m.group(1), m.group(2), m.group(3), m.group(4), m.group(5).strip() or "-"])
write("ctx_lock.tsv", ["arm", "ctest -j", "exit", "summary", "failed"], cl)

# binaries
mb = {l.split()[1]: l.split()[0] for l in lines("final", "rig", "bin-md5-base.txt") if len(l.split()) == 2}
mf = {l.split()[1]: l.split()[0] for l in lines("rig", "bin-md5-head.txt") if len(l.split()) == 2}
mh = {l.split()[1]: l.split()[0] for l in lines("final", "rig", "bin-md5-head.txt") if len(l.split()) == 2}
bins = [["tarball", "base llama.cpp-20261125-caf27fdae-pascal-p106-v5-cand-b12723.tar.gz; first "
         + (md5_first[0].split()[1] if md5_first else "-") + "; final " + (md5[0].split()[1] if md5 else "-"),
         "779a6b2473045c77a643a9871ffbc96f", md5_first[0].split()[0] if md5_first else "-", md5[0].split()[0] if md5 else "-"]]
for n in sorted(set(mb) | set(mf) | set(mh)):
    bins.append(["bin/" + n, "", mb.get(n, "-"), mf.get(n, "-"), mh.get(n, "-")])
write("binaries.tsv", ["file", "name", "base md5 (caf27fdae)", "first md5 (d94081066)", "final md5 (357ead6d8)"], bins)
write("checks.tsv", ["check", BASE, HEAD, "verdict", "detail"], checks)
