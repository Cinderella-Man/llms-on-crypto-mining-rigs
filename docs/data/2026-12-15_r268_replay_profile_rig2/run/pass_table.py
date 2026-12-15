#!/usr/bin/env python3
"""pass_table.py: every main pass of one generation request of a deep-lane load, with the time its launch groups take
by kind, for R268 (Q1999): which kernels a verify pass of Flash-Next runs with upstream's replay rollback
(LLAMA_RS_REPLAY=1) and without it, pass by pass, so that a pass's time can be set beside the number of kept tokens it
replays.

  python3 -I pass_table.py --verify-parts <2026-11-10_served_verify_parts/run/verify_parts.py> PIECE.csv \
      [--gap-ms 3000] [--skip 3] [--tol 0.12] [--other-regex mtp_] [--event-us 7.6] > passes.tsv

PIECE.csv is one request of a group-mode GGML_CUDA_PROFILE trace (split_trace.py's output: device, eval, host_ms,
group, label, us). The passes are cut by verify_parts.py's own cut_trace (the same main passes, prompt passes, steps,
typical steps and last pass as its tables). Per main pass, summed over every card, with --event-us subtracted per
launch group (the profiler's own cost, as verify_parts.py does), the first rule that matches wins:
  gdn_ms      launch groups whose first op is GATED_DELTA_NET (the recurrence, with the copies fused into it: the
              fork's snapshot slots, or the replay's state and pending inputs)
  conv_ms     the short convolution and its conv-state write: first op GDN_CONV (the fork's fused kernel: convolution,
              SiLU, q and k normalization and the state copy in one launch), or SSM_CONV (upstream's), or a label with
              conv_input (upstream's gather of the conv history and the new tokens), or a CPY into cache_r_l (upstream's
              conv-state write)
  qknorm_ms   RMS_NORM+SCALE launch groups (upstream's q and k normalization, which the fork's GDN_CONV holds inside)
  rs_ms       the recurrent state's other rows: the replay's pending inputs (cache_spk, cache_spv, cache_spgb), the
              state rows (cache_s_l), the PLE conv history (cache_ple_r), the snapshot pick (s_slot, ARANGE), FILLs of
              cache rows (RS_RX below)
  other_ms    every other launch group
  pass_ms     the pass, all launch groups
Columns: pass, kind (prompt, step, last), step (the generation step's index, -1 for others), typical (verify_parts.py's
rule), draft_passes_after, cards, gdn_ms, conv_ms, qknorm_ms, rs_ms, other_ms, pass_ms, gdn_groups, groups (launch
groups of the pass, every card). Standard library only.
"""
import argparse, importlib.util, re, sys

CONV_RX = re.compile(r"conv_input|^CPY cache_r_l")
RS_RX = re.compile(r"cache_sp(k|v|gb)_|cache_s_l|cache_ple_r|s_slot|^ARANGE |^FILL cache_")


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("piece")
    ap.add_argument("--verify-parts", required=True)
    ap.add_argument("--gap-ms", type=float, default=3000.0)
    ap.add_argument("--skip", type=int, default=3)
    ap.add_argument("--tol", type=float, default=0.12)
    ap.add_argument("--other-regex", default="mtp_")
    ap.add_argument("--event-us", type=float, default=7.6)
    a = ap.parse_args()
    vp = load_mod(a.verify_parts, "verify_parts")
    _, evs = vp.read_evals(a.piece, re.compile(a.other_regex))
    passes, requests, info = vp.cut_trace(evs, a.gap_ms, a.skip, a.tol)
    out = sys.stdout
    out.write("pass\tkind\tstep\ttypical\tdraft_passes_after\tcards\tgdn_ms\tconv_ms\tqknorm_ms\trs_ms\tother_ms\tpass_ms\t"
              "gdn_groups\tgroups\n")
    for p in passes:
        if not p["request"]:
            continue
        sums = {"gdn": 0.0, "conv": 0.0, "qknorm": 0.0, "rs": 0.0, "other": 0.0}
        ngdn = ng = 0
        for e in p["evs"]:
            for r in e["rows"]:
                us = max(0.0, float(r["us"]) - a.event_us)
                lab = r["label"]
                op = vp.first_op(lab)
                ng += 1
                if op == "GATED_DELTA_NET":
                    sums["gdn"] += us
                    ngdn += 1
                elif op in ("GDN_CONV", "SSM_CONV") or CONV_RX.search(lab):
                    sums["conv"] += us
                elif lab.startswith("RMS_NORM+SCALE "):
                    sums["qknorm"] += us
                elif RS_RX.search(lab):
                    sums["rs"] += us
                else:
                    sums["other"] += us
        tot = sum(sums.values())
        out.write("%d\t%s\t%d\t%d\t%d\t%d\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%.4f\t%d\t%d\n" % (
            p["j"], p["kind"], p["i"], p["typical"], p["n_dp"], len(p["evs"]), sums["gdn"] / 1000,
            sums["conv"] / 1000, sums["qknorm"] / 1000, sums["rs"] / 1000, sums["other"] / 1000, tot / 1000, ngdn,
            ng))


if __name__ == "__main__":
    main()
