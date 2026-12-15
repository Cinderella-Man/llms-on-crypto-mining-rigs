#!/usr/bin/env python3
"""hc_profile.py TABLES NAME BASE=CSV ARM=CSV [ARM=CSV ...]

R264 (Q1988): the launch groups of Flash-Next's decode step from GGML_CUDA_PROFILE traces in group mode (columns
device,eval,host_ms,group,label,us; the fork's profiler), the fused hyper-connection read (GGML_CUDA_HC_FUSED=1)
against unset. Standard library only.

Per trace and device, the target model's pass is the evaluation kind (by its number of launch groups) that is most
frequent among the kinds with at least 10 passes and at least 60 % of the largest group count of such kinds: the MTP
draft's passes (fewer groups, more passes) and prompt micro-batches (more groups, a few passes) run other graphs on
the same cards. Of those passes, the ones whose GPU time is above 1.5 times the
device's median are left out (prompt passes of the same graph). A step is one such pass on every device, so a step's
figure is the sum over the devices of the per-device means.

Each launch group is keyed by its signature: its ops joined by "+" and the names of its matrix products' weights
(without their shapes), or the first node's name, with an unnamed node's index ("node_1021") dropped, since the
switch changes the graph's order. A signature whose count a step falls with the switch is replaced
work; one that only the switched arm has is the new kernels. The fused read is one launch group (kernel 1 and
kernel 2 back to back, its label holding DSV4_HC_PRE); the lone write is "SIGMOID+SCALE+DSV4_HC_POST".

Writes to TABLES:
  graphs_NAME.tsv   per trace and device: each evaluation kind (groups) with its passes and median GPU us
  steps_NAME.tsv    per trace: devices, passes kept per device (min), launch groups a step, GPU us a step (the
                    sum of the timed groups), and the hyper-connection groups and their us a step
  sigs_NAME.tsv     per signature: groups a step and us a step per trace, and each arm's difference to BASE
  hc_NAME.tsv       per arm against BASE: the replaced signatures' us a step (BASE's less the arm's, where the count
                    falls), the new signatures' us a step, the net, and the same per hyper-connection group
                    the same less the profiler's own cost, EVENT_US microseconds a group (default 7.6: C140's
                    `graph+events` less `graph` on a P106, docs/data/2026-11-04_megakernel_rig/), an estimate; and the
                    fused read's launch group (kernel 1 and kernel 2) per call, with and without that cost
The profiler adds its own events to every group, so fewer groups also mean less profiler time: the unprofiled step is
the deep lane's.
"""
import collections, csv, os, re, statistics, sys

HC_WEIGHTS = ("hc_attn_down", "hc_attn_up", "hc_attn_inject", "hc_ffn_down", "hc_ffn_up", "hc_ffn_inject")
HC_OPS = ("DSV4_HC_PRE", "DSV4_HC_POST")
MIN_PASSES = 10  # an evaluation kind with fewer passes on a device is a prompt or a one-off graph, never the target's


def signature(label):
    parts = label.split(" ")
    ops = parts[0]
    # an unnamed node is "node_<its index in the graph>", and the switch changes the graph's order
    names = [re.sub(r"^node_\d+$", "node", p.split(":")[0]) for p in parts[1:] if p]
    return ops + (" " + " ".join(names) if names else "")


def is_hc(sig):
    ops, _, names = sig.partition(" ")
    if any(o in ops.split("+") for o in HC_OPS):
        return True
    return any(n in HC_WEIGHTS for n in names.split())


def read(path):
    """-> {device: {eval: [(sig, us)]}}"""
    ev = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            try:
                g = int(row["group"])
            except (ValueError, KeyError):
                continue
            if g < 0:
                continue
            ev[int(row["device"])][int(row["eval"])].append((signature(row["label"]), float(row["us"])))
    return ev


def target(evals):
    """the target passes of one device: [(sig, us) list], and the kinds table"""
    counts = collections.Counter(len(v) for v in evals.values())
    mx = max(c for c, n in counts.items() if n >= MIN_PASSES)
    cand = {c: n for c, n in counts.items() if c >= 0.6 * mx and n >= MIN_PASSES}
    tc = max(cand, key=lambda c: (cand[c], c))
    kinds = []
    for c, n in sorted(counts.items()):
        tot = [sum(u for _, u in v) for v in evals.values() if len(v) == c]
        kinds.append((c, n, statistics.median(tot), c == tc))
    passes = [v for v in evals.values() if len(v) == tc]
    med = statistics.median(sum(u for _, u in v) for v in passes)
    kept = [v for v in passes if sum(u for _, u in v) <= 1.5 * med]
    return kept, kinds


def per_step(trace):
    """-> (devices, min passes, {sig: [groups a step, us a step]}, kinds by device)"""
    sigs = collections.defaultdict(lambda: [0.0, 0.0])
    kinds, npass = {}, []
    for d in sorted(trace):
        kept, kinds[d] = target(trace[d])
        npass.append(len(kept))
        acc = collections.defaultdict(lambda: [0, 0.0])
        for v in kept:
            for s, u in v:
                acc[s][0] += 1
                acc[s][1] += u
        for s, (n, u) in acc.items():
            sigs[s][0] += n / len(kept)
            sigs[s][1] += u / len(kept)
    return len(trace), min(npass), sigs, kinds


def main():
    if len(sys.argv) < 5:
        sys.exit(__doc__)
    out, name = sys.argv[1], sys.argv[2]
    ev = float(os.environ.get("EVENT_US", "7.6"))
    arms = [a.split("=", 1) for a in sys.argv[3:]]
    os.makedirs(out, exist_ok=True)
    res = {}
    for arm, path in arms:
        res[arm] = per_step(read(path))
    base = arms[0][0]
    with open(f"{out}/graphs_{name}.tsv", "w") as f:
        f.write("trace\tdevice\tgroups\tpasses\tmedian_us\ttarget\n")
        for arm, _ in arms:
            for d, ks in res[arm][3].items():
                for c, n, m, t in ks:
                    f.write(f"{arm}\t{d}\t{c}\t{n}\t{m:.2f}\t{int(t)}\n")
    with open(f"{out}/steps_{name}.tsv", "w") as f:
        f.write("trace\tdevices\tpasses_min\tgroups_step\tus_step\thc_groups_step\thc_us_step\n")
        for arm, _ in arms:
            nd, npass, sigs, _ = res[arm]
            g = sum(v[0] for v in sigs.values())
            u = sum(v[1] for v in sigs.values())
            hg = sum(v[0] for s, v in sigs.items() if is_hc(s))
            hu = sum(v[1] for s, v in sigs.items() if is_hc(s))
            f.write(f"{arm}\t{nd}\t{npass}\t{g:.2f}\t{u:.2f}\t{hg:.2f}\t{hu:.2f}\n")
    allsigs = sorted(set().union(*(res[a][2].keys() for a, _ in arms)))
    with open(f"{out}/sigs_{name}.tsv", "w") as f:
        cols = []
        for arm, _ in arms:
            cols += [f"{arm}_groups", f"{arm}_us"]
        for arm, _ in arms[1:]:
            cols += [f"{arm}_less_{base}_groups", f"{arm}_less_{base}_us"]
        f.write("signature\thc\t" + "\t".join(cols) + "\n")
        for s in allsigs:
            vals = []
            for arm, _ in arms:
                n, u = res[arm][2].get(s, (0.0, 0.0))
                vals += [f"{n:.2f}", f"{u:.2f}"]
            b = res[base][2].get(s, (0.0, 0.0))
            for arm, _ in arms[1:]:
                n, u = res[arm][2].get(s, (0.0, 0.0))
                vals += [f"{n - b[0]:+.2f}", f"{u - b[1]:+.2f}"]
            f.write(f"{s}\t{int(is_hc(s))}\t" + "\t".join(vals) + "\n")
    with open(f"{out}/hc_{name}.tsv", "w") as f:
        f.write("arm\tagainst\treplaced_groups_step\treplaced_us_step\tnew_groups_step\tnew_us_step\tnet_us_step"
                "\treplaced_us_a_group\tnew_us_a_group\tall_groups_less\tall_us_less\tevent_us\treplaced_us_step_est"
                "\tnew_us_step_est\tnet_us_step_est\tall_us_less_est\tread_calls_step\tread_us_a_call"
                "\tread_us_a_call_est\n")
        b = res[base][2]
        for arm, _ in arms[1:]:
            a = res[arm][2]
            rg = ru = ng = nu = 0.0
            for s in allsigs:
                bn, bu = b.get(s, (0.0, 0.0))
                an, au = a.get(s, (0.0, 0.0))
                if bn == 0 and an > 0:
                    ng += an
                    nu += au
                elif an < bn - 0.5:
                    rg += bn - an
                    ru += bu - au
            tb = sum(v[1] for v in b.values())
            ta = sum(v[1] for v in a.values())
            gb = sum(v[0] for v in b.values())
            ga = sum(v[0] for v in a.values())
            rn, nn = ru - ev * rg, nu - ev * ng
            rc = sum(v[0] for s, v in a.items() if "DSV4_HC_PRE" in s.split(" ")[0].split("+") and "+" in s.split(" ")[0])
            rcu = sum(v[1] for s, v in a.items() if "DSV4_HC_PRE" in s.split(" ")[0].split("+") and "+" in s.split(" ")[0])
            f.write(f"{arm}\t{base}\t{rg:.2f}\t{ru:.2f}\t{ng:.2f}\t{nu:.2f}\t{nu - ru:+.2f}\t"
                    f"{ru / rg if rg else 0:.2f}\t{nu / ng if ng else 0:.2f}\t{gb - ga:.2f}\t{tb - ta:.2f}\t{ev:.2f}\t"
                    f"{rn:.2f}\t{nn:.2f}\t{nn - rn:+.2f}\t{tb - ta - ev * (gb - ga):+.2f}\t{rc:.2f}\t"
                    f"{rcu / rc if rc else 0:.2f}\t{rcu / rc - ev if rc else 0:.2f}\n")
    for fn in ("steps", "hc"):
        print(open(f"{out}/{fn}_{name}.tsv").read())


if __name__ == "__main__":
    main()
