#!/usr/bin/env python3
"""changed_sigs.py SIGS_TSV > changed.tsv

R275 (Q2016): from gdn_profile.py's sigs_<set>.tsv (R266, docs/data/2026-12-15_r266_gdn_floor_rig2/run/), the launch
groups that show which path ran a delta-net layer: every signature whose groups a step differ from the set's first
trace in any other trace by more than half a group, and every signature that includes the delta-net update
(GATED_DELTA_NET). A signature is a launch group's ops joined by "+" (views and reshapes left out, unary ops by
their own name) and its first node's or its products' weight names; one with GATED_DELTA_NET and RMS_NORM is
upstream's prologue (the q/k norms, gates and update in one launch), MUL_MAT+SIGMOID+MUL_MAT+ADD+SOFTPLUS+MUL the
fork's gates block (GGML_CUDA_GDN_AB), and a GATED_DELTA_NET group without the norms the update alone. Columns: the signature, then per trace its groups and us a step, as in
the input. Standard library only.
"""
import csv, sys

rows = list(csv.reader(open(sys.argv[1]), delimiter="\t"))
hdr, body = rows[0], rows[1:]
traces = [h[:-len("_groups")] for h in hdr if h.endswith("_groups") and "_less_" not in h]
gi = {t: hdr.index(f"{t}_groups") for t in traces}
ui = {t: hdr.index(f"{t}_us") for t in traces}
w = csv.writer(sys.stdout, delimiter="\t", lineterminator="\n")
w.writerow(["signature"] + [c for t in traces for c in (f"{t}_groups", f"{t}_us")])
for r in body:
    g = {t: float(r[gi[t]]) for t in traces}
    base = g[traces[0]]
    if r[1] == "1" or "GATED_DELTA_NET" in r[0] or any(abs(g[t] - base) > 0.5 for t in traces[1:]):
        w.writerow([r[0]] + [v for t in traces for v in (r[gi[t]], r[ui[t]])])
