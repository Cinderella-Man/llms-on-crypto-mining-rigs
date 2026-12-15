#!/usr/bin/env python3
"""R265: the lookahead's counters on the agent check, per task and per run, and a fit of a guess's cost per request.

  python3 -I la_agent.py AGENT_DIR RUN... > la_agent.md      (writes la_tasks.tsv and la_requests.tsv beside stdout's
                                                              folder when --tsv-dir is given)

AGENT_DIR is the check's collected agent/ folder (res/<run>/<task>/a<n>/metrics_before.txt and metrics_after.txt,
written by run.py around each attempt; proxy.jsonl with every request's `timings`).

1. Per run and task (first attempts): the /metrics counters' growth over the task: spec_lookahead_windows_total,
   _held_total, _dropped_total, spec_decode_num_drafts_total (verify steps), spec_decode_num_accepted_tokens_total and
   tokens_predicted_total; per run their sums, the share of verify steps that guessed and of guesses that held.
2. Per run, from the proxy log: the requests' own counts (timings lookahead_n, _held, _dropped), which must sum to
   the same totals.
3. Q593's kind of fit, over the generation of every request of a run (least squares, no intercept):
   predicted_ms = a * steps + k * steps * context_k + b * held + c * dropped
   steps = predicted_n - draft_n_accepted (the passes through the cards), context_k = the request's middle context in
   thousands of tokens (cache_n + prompt_n + predicted_n / 2). b and c are what a held and a dropped guess add to a
   step beyond a plain one; the preset's runs fit a and k alone. Standard library only.
"""
import argparse
import csv
import json
import os
import re
import statistics

KEYS = ["spec_lookahead_windows_total", "spec_lookahead_held_total", "spec_lookahead_dropped_total",
        "spec_decode_num_drafts_total", "spec_decode_num_accepted_tokens_total", "tokens_predicted_total"]
SHORT = ["windows", "held", "dropped", "verify_steps", "accepted", "tokens"]


def metrics(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path):
        m = re.match(r"^llamacpp:(\w+)\s+([-0-9.e+]+)$", line.strip())
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def solve(rows, ys):
    """least squares by the normal equations (Gauss-Jordan), rows of features."""
    n = len(rows[0])
    A = [[sum(r[i] * r[j] for r in rows) for j in range(n)] + [sum(r[i] * y for r, y in zip(rows, ys))] for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(A[k][i]))
        A[i], A[p] = A[p], A[i]
        if abs(A[i][i]) < 1e-12:
            return None
        for k in range(n):
            if k != i:
                f = A[k][i] / A[i][i]
                A[k] = [x - f * y for x, y in zip(A[k], A[i])]
    beta = [A[i][n] / A[i][i] for i in range(n)]
    fit = [sum(b * x for b, x in zip(beta, r)) for r in rows]
    my = statistics.mean(ys)
    ss = sum((y - my) ** 2 for y in ys)
    r2 = 1 - sum((y - f) ** 2 for y, f in zip(ys, fit)) / ss if ss else float("nan")
    return beta, r2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("agent")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--tsv-dir")
    a = ap.parse_args()
    res = os.path.join(a.agent, "res")

    print("## 1. The lookahead's /metrics counters per task (first attempts)\n")
    tasks_rows = []
    tot = {}
    for run in a.runs:
        d = os.path.join(res, run)
        if not os.path.isdir(d):
            continue
        for task in sorted(os.listdir(d)):
            ad = os.path.join(d, task, "a1")
            b, e = metrics(os.path.join(ad, "metrics_before.txt")), metrics(os.path.join(ad, "metrics_after.txt"))
            if not e:
                continue
            v = [int(round(e.get(k, 0) - b.get(k, 0))) for k in KEYS]
            tasks_rows.append([run, task] + v)
            t = tot.setdefault(run, [0] * len(KEYS))
            for i, x in enumerate(v):
                t[i] += x
    print("| run | task | " + " | ".join(SHORT) + " |")
    print("|---|---|" + "---:|" * len(SHORT))
    for r in tasks_rows:
        print("| " + " | ".join(str(x) for x in r) + " |")
    print("\n| run | " + " | ".join(SHORT) + " | guessed share of verify steps | held share of guesses | tokens a verify step |")
    print("|---|" + "---:|" * (len(SHORT) + 3))
    for run in a.runs:
        if run not in tot:
            continue
        w, h, dr, vs, acc, tk = tot[run]
        print(f"| {run} | " + " | ".join(str(x) for x in tot[run]) +
              f" | {w / vs * 100 if vs else 0:.2f} % | {h / w * 100 if w else 0:.2f} % | {(vs + acc) / vs if vs else 0:.3f} |")

    print("\n## 2. The same counts from each request's timings (proxy log)\n")
    reqs = {}
    for line in open(os.path.join(a.agent, "proxy.jsonl")):
        try:
            o = json.loads(line)
        except ValueError:
            continue
        t = o.get("timings") or {}
        run = (o.get("tag") or "").split("/")[0]
        if run not in a.runs or not t.get("predicted_n"):
            continue
        reqs.setdefault(run, []).append(t)
    print("| run | requests | lookahead_n | held | dropped | requests with a guess |")
    print("|---|---:|---:|---:|---:|---:|")
    for run in a.runs:
        rs = reqs.get(run, [])
        print(f"| {run} | {len(rs)} | {sum(t.get('lookahead_n', 0) for t in rs)} | {sum(t.get('lookahead_held', 0) for t in rs)} | "
              f"{sum(t.get('lookahead_dropped', 0) for t in rs)} | {sum(1 for t in rs if t.get('lookahead_n', 0) > 0)} |")

    print("\n## 3. A guess's cost per request (least squares over a run's requests, ms)\n")
    print("predicted_ms = a·steps + k·steps·context_k + b·held + c·dropped\n")
    print("| run | requests | a (ms a step at no context) | k (ms a step per 1,000 tokens) | b (a held guess) | c (a dropped guess) | R² |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    req_rows = []
    for run in a.runs:
        rs = [t for t in reqs.get(run, []) if t.get("predicted_n", 0) >= 8]
        rows, ys = [], []
        la = any(t.get("lookahead_n", 0) for t in rs)
        for t in rs:
            steps = t["predicted_n"] - t.get("draft_n_accepted", 0)
            ctx = (t.get("cache_n", 0) + t.get("prompt_n", 0) + t["predicted_n"] / 2) / 1000
            x = [steps, steps * ctx]
            if la:
                x += [t.get("lookahead_held", 0), t.get("lookahead_dropped", 0)]
            rows.append(x)
            ys.append(t["predicted_ms"])
            req_rows.append([run, t["predicted_n"], steps, f"{ctx:.3f}", t.get("lookahead_n", 0), t.get("lookahead_held", 0),
                             t.get("lookahead_dropped", 0), f"{t['predicted_ms']:.3f}"])
        if len(rows) < 5:
            continue
        r = solve(rows, ys)
        if not r:
            continue
        beta, r2 = r
        bb = f"{beta[2]:+.2f}" if la else "—"
        cc = f"{beta[3]:+.2f}" if la else "—"
        print(f"| {run} | {len(rows)} | {beta[0]:.2f} | {beta[1]:.3f} | {bb} | {cc} | {r2:.4f} |")

    if a.tsv_dir:
        with open(os.path.join(a.tsv_dir, "la_tasks.tsv"), "w") as f:
            f.write("\t".join(["run", "task"] + SHORT) + "\n")
            for r in tasks_rows:
                f.write("\t".join(map(str, r)) + "\n")
        with open(os.path.join(a.tsv_dir, "la_requests.tsv"), "w") as f:
            f.write("run\tpredicted_n\tsteps\tcontext_k\tlookahead_n\theld\tdropped\tpredicted_ms\n")
            for r in req_rows:
                f.write("\t".join(map(str, r)) + "\n")


if __name__ == "__main__":
    main()
