#!/usr/bin/env python3
"""Drive Strata's main engine (`strata --serve`) through its line protocol for the P106 feasibility runs on the quality machine.

    run_strata.py OUT_DIR EXE IDS_FILE [--sizes 512:1,4096:1] [--gen 128] -- <engine args...>

Starts the engine with the given arguments (the environment is inherited: STRATA_EMULATE_CC, CUDA_VISIBLE_DEVICES, ...),
waits for READY, sends greedy GEN requests with prompts cut from IDS_FILE (comma-separated token ids) at fixed offsets,
and writes:
  OUT_DIR/results.jsonl  one line per request: sizes, the engine's DONE fields, the generated ids and their hash
  OUT_DIR/engine.err     the engine's stderr (its start-up lines say where every stage's memory went)
  OUT_DIR/mem.tsv        every 2 s: the engine's VmRSS, RssShmem, VmLck, VmPin (kB), system MemAvailable (kB), and
                         each GPU's used memory (MiB) from nvidia-smi
  OUT_DIR/summary.txt    load time, peak host memory, peak GPU memory, per-request speed fields
Speeds on the quality machine are not P106 speeds and are not reported as results; they are kept only to see that a run worked.
"""
import argparse, hashlib, json, os, subprocess, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("exe"); ap.add_argument("ids")
ap.add_argument("--sizes", default="512:1,4096:1")
ap.add_argument("--gen", type=int, default=128)
ap.add_argument("--load-timeout", type=float, default=2400)
ap.add_argument("--timeout", type=float, default=1800)
argv = sys.argv[1:]
cut = argv.index("--") if "--" in argv else len(argv)
a = ap.parse_args(argv[:cut])
eargs = argv[cut + 1:]
os.makedirs(a.out, exist_ok=True)
ids = [int(x) for x in open(a.ids).read().split(",") if x.strip()]
OFFS = [300000, 0, 100000, 10000, 200000, 400000]

cmd = [a.exe, "--serve"] + eargs
err = open(os.path.join(a.out, "engine.err"), "w")
err.write("=== cmd: " + " ".join(cmd) + "\n=== env: " + " ".join(
    f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith(("STRATA_", "CUDA_", "FNX_"))) + "\n")
err.flush()
t0 = time.time()
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)

stop_mon = False
peaks = {"anon": 0, "rss": 0, "shmem": 0, "lck": 0, "pin": 0, "avail_min": 1 << 62, "gpu": {}, "cg": 0, "cg_peak": 0, "cg_events": ""}
def cgroup_dir():
    try:
        for line in open(f"/proc/{p.pid}/cgroup"):
            if line.startswith("0::"):
                return "/sys/fs/cgroup" + line.strip()[3:]
    except OSError:
        pass
    return ""
def read_int(path):
    try:
        return int(open(path).read().split()[0])
    except (OSError, ValueError, IndexError):
        return 0
def monitor():
    cg = cgroup_dir()
    with open(os.path.join(a.out, "mem.tsv"), "w") as m:
        m.write(f"# cgroup {cg}\n")
        m.write("t_s\tvmrss_kb\trssshmem_kb\tvmlck_kb\tvmpin_kb\tmemavail_kb\tcgroup_current_b\trssanon_kb\trssfile_kb\tgpu_used_mib\n")
        while not stop_mon and p.poll() is None:
            st = {}
            try:
                for line in open(f"/proc/{p.pid}/status"):
                    k, _, v = line.partition(":")
                    if k in ("VmRSS", "RssShmem", "VmLck", "VmPin", "RssAnon", "RssFile"):
                        st[k] = int(v.split()[0])
            except OSError:
                break
            avail = 0
            for line in open("/proc/meminfo"):
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1])
            try:
                g = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=20).stdout.strip().replace("\n", " ")
            except Exception:
                g = ""
            cgc = read_int(cg + "/memory.current") if cg else 0
            peaks["cg"] = max(peaks["cg"], cgc)
            if cg:
                peaks["cg_peak"] = max(peaks["cg_peak"], read_int(cg + "/memory.peak"))
                try:
                    peaks["cg_events"] = " ".join(open(cg + "/memory.events").read().split())
                except OSError:
                    pass
            m.write(f"{time.time() - t0:.1f}\t{st.get('VmRSS', 0)}\t{st.get('RssShmem', 0)}\t{st.get('VmLck', 0)}\t"
                    f"{st.get('VmPin', 0)}\t{avail}\t{cgc}\t{st.get('RssAnon', 0)}\t{st.get('RssFile', 0)}\t{g}\n")
            m.flush()
            peaks["anon"] = max(peaks["anon"], st.get("RssAnon", 0)); peaks["rss"] = max(peaks["rss"], st.get("VmRSS", 0)); peaks["shmem"] = max(peaks["shmem"], st.get("RssShmem", 0))
            peaks["lck"] = max(peaks["lck"], st.get("VmLck", 0)); peaks["pin"] = max(peaks["pin"], st.get("VmPin", 0))
            peaks["avail_min"] = min(peaks["avail_min"], avail)
            for item in [x for x in g.replace(", ", ",").split(" ") if "," in x]:
                i, used = item.split(",")
                peaks["gpu"][i] = max(peaks["gpu"].get(i, 0), int(used))
            time.sleep(2)
mt = threading.Thread(target=monitor, daemon=True); mt.start()

def readline(deadline):
    out = []
    th = threading.Thread(target=lambda: out.append(p.stdout.readline()), daemon=True)
    th.start(); th.join(max(1, deadline - time.time()))
    if not out: raise TimeoutError("engine silent")
    if out[0] == "": raise RuntimeError(f"engine exited ({p.poll()})")
    return out[0].rstrip("\n")

def smaps_summary(tag):
    """Rss and Anonymous kB of the engine's mappings grouped by backing name, the largest first (OUT/smaps_<tag>.txt)."""
    agg = {}
    cur = None
    try:
        for line in open(f"/proc/{p.pid}/smaps"):
            f = line.split()
            if not f: continue
            if "-" in f[0] and len(f) >= 5 and not f[0].endswith(":"):
                cur = f[5] if len(f) > 5 else "[anon]"
                if cur.startswith("/dev/nvidia"): cur = "/dev/nvidia*"
                agg.setdefault(cur, [0, 0, 0])
                agg[cur][2] += 1
            elif f[0] == "Rss:" and cur is not None:
                agg[cur][0] += int(f[1])
            elif f[0] == "Anonymous:" and cur is not None:
                agg[cur][1] += int(f[1])
    except OSError as e:
        return
    big = []
    try:
        cur = None
        for line in open(f"/proc/{p.pid}/smaps"):
            f = line.split()
            if not f: continue
            if "-" in f[0] and len(f) >= 5 and not f[0].endswith(":"):
                lo, hi = (int(x, 16) for x in f[0].split("-"))
                cur = [hi - lo, 0, 0, f[1], f[5] if len(f) > 5 else "[anon]"]
                big.append(cur)
            elif f[0] == "Rss:" and cur is not None: cur[1] = int(f[1])
            elif f[0] == "Anonymous:" and cur is not None: cur[2] = int(f[1])
    except OSError:
        pass
    big.sort(key=lambda m: -m[1])
    with open(os.path.join(a.out, f"smaps_{tag}_largest.txt"), "w") as o:
        o.write("size_kib\trss_kib\tanon_kib\tperms\tname\n")
        for size, rss, anon, perms, name in big[:60]:
            o.write(f"{size // 1024}\t{rss}\t{anon}\t{perms}\t{name}\n")
    with open(os.path.join(a.out, f"smaps_{tag}.txt"), "w") as o:
        o.write("rss_mib\tanon_mib\tmappings\tname\n")
        for name, (rss, anon, n) in sorted(agg.items(), key=lambda kv: -kv[1][0]):
            if rss >= 4096:
                o.write(f"{rss // 1024}\t{anon // 1024}\t{n}\t{name}\n")

summary = []
def finish(status):
    global stop_mon
    stop_mon = True
    time.sleep(2.5)
    summary.append(f"status {status}")
    summary.append(f"peak host: RssAnon {peaks['anon'] / 1024:.0f} MiB, VmRSS {peaks['rss'] / 1024:.0f} MiB, RssShmem {peaks['shmem'] / 1024:.0f} MiB, "
                   f"VmLck {peaks['lck'] / 1024:.0f} MiB, VmPin {peaks['pin'] / 1024:.0f} MiB; lowest MemAvailable "
                   f"{peaks['avail_min'] / 1048576:.1f} GiB")
    summary.append("peak GPU memory used, MiB: " + ", ".join(f"GPU{k} {v}" for k, v in sorted(peaks["gpu"].items())))
    summary.append(f"cgroup: highest memory.current sampled {peaks['cg'] / 1048576:.0f} MiB, memory.peak "
                   f"{peaks['cg_peak'] / 1048576:.0f} MiB, events: {peaks['cg_events']}")
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(summary) + "\n")
    print("\n".join(summary), flush=True)

try:
    dl = time.time() + a.load_timeout
    while True:
        line = readline(dl)
        if line.startswith("READY"): break
    load_s = time.time() - t0
    summary.append(f"READY after {load_s:.0f} s: {line}")
    print(summary[-1], flush=True)
    smaps_summary("ready")
    res = open(os.path.join(a.out, "results.jsonl"), "w")
    k = 0
    for item in a.sizes.split(","):
        parts = item.split(":")
        size = int(parts[0]); n = int(parts[1]) if len(parts) > 1 else 1
        for r in range(n):
            off = OFFS[k % len(OFFS)]; k += 1
            prompt = ids[off:off + size]
            p.stdin.write(f"GEN {a.gen} temperature=0 seed=1 " + ",".join(map(str, prompt)) + "\n"); p.stdin.flush()
            toks, done = [], None
            t1 = time.time(); dl = t1 + a.timeout
            while True:
                line = readline(dl)
                f = line.split()
                kk = f[0] if f else ""
                if kk == "T": toks.append(int(f[1]))
                elif kk == "DONE": done = f; break
                elif kk == "ERR": raise RuntimeError(line)
            rec = dict(size=size, round=r, offset=off, gen=a.gen, done=" ".join(done), wall_s=round(time.time() - t1, 2),
                       tok_hash=hashlib.sha256(",".join(map(str, toks)).encode()).hexdigest()[:16], toks=toks)
            res.write(json.dumps(rec) + "\n"); res.flush()
            summary.append(f"request {size} r{r}: {len(toks)} tokens, hash {rec['tok_hash']}, DONE {' '.join(done[:9])}")
            print(summary[-1], flush=True)
    smaps_summary("after")
    p.stdin.write("STOP\n"); p.stdin.close()
    try:
        p.wait(180)
    except subprocess.TimeoutExpired:
        p.kill(); summary.append("engine did not exit within 180 s of STOP: killed")
    finish("ok")
except Exception as e:
    try: p.kill()
    except Exception: pass
    finish(f"FAILED: {e!r}")
    sys.exit(1)
