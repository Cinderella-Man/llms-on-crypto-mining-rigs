"""Tables from run/allreduce.sh's output folder: each arm's time per operation (µs, nccl-tests' out-of-place and in-place
columns) by message size, and the count of wrong values (sendrecv_perf prints N/A for its in-place pass). NCCL's own
log lines (NCCL_DEBUG=INFO, which name the host) are dropped, also where one cut a result row in two.
Usage: python3 -I allreduce_table.py <OUT>/out [arms ...]   writes allreduce.csv and allreduce.md beside the folder"""
import csv
import os
import re
import sys

ARMS = ["ar9", "ar9f32", "ar9graph", "ar4", "ar9def", "sr01", "sr34", "sr05", "arLL", "arLL128", "arSimple",
        "arTree", "arTreeLL", "arMemcpy", "arCh1", "sr34memcpy"]
WHAT = {
    "ar9": "all-reduce, 9 cards, BF16",
    "ar9f32": "all-reduce, 9 cards, F32",
    "ar9graph": "all-reduce, 9 cards, BF16, CUDA graph",
    "ar4": "all-reduce, cards 0-3 (one switch), BF16",
    "ar9def": "all-reduce, 9 cards, BF16, NCCL's default buffers",
    "sr01": "send+receive, cards 0 and 1 (one switch)",
    "sr34": "send+receive, cards 3 and 4 (switch to chipset)",
    "sr05": "send+receive, cards 0 and 5 (across switches)",
    "arLL": "all-reduce, 9 cards, BF16, NCCL_PROTO=LL",
    "arLL128": "all-reduce, 9 cards, BF16, NCCL_PROTO=LL128",
    "arSimple": "all-reduce, 9 cards, BF16, NCCL_PROTO=Simple",
    "arTree": "all-reduce, 9 cards, BF16, NCCL_ALGO=Tree",
    "arTreeLL": "all-reduce, 9 cards, BF16, NCCL_ALGO=Tree NCCL_PROTO=LL",
    "arMemcpy": "all-reduce, 9 cards, BF16, NCCL_SHM_USE_CUDA_MEMCPY=1",
    "arCh1": "all-reduce, 9 cards, BF16, one channel",
    "sr34memcpy": "send+receive, cards 3 and 4, NCCL_SHM_USE_CUDA_MEMCPY=1",
}
LOG = re.compile(r"[A-Za-z][\w.-]*:\d+:\d+ \[\d+\] NCCL (?:INFO|WARN)[^\n]*\n")
ROW = re.compile(r"^\s*(\d+)\s+(\d+)\s+(\w+)\s+(\w+)\s+(-?\d+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+|N/A)\s+"
                 r"([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+|N/A)\s*$")


def rows(path):
    text = LOG.sub("", open(path, encoding="utf-8", errors="replace").read())
    out = {}
    for line in text.split("\n"):
        m = ROW.match(line)
        if m:
            wrong = sum(int(g) for g in (m.group(9), m.group(13)) if g != "N/A")
            out[int(m.group(1))] = (float(m.group(6)), float(m.group(10)), wrong)
    return out


def main():
    d = sys.argv[1]
    arms = sys.argv[2:] or [a for a in ARMS if os.path.exists(os.path.join(d, a + ".txt"))]
    data = {a: rows(os.path.join(d, a + ".txt")) for a in arms}
    sizes = sorted({s for r in data.values() for s in r})
    base = os.path.dirname(os.path.abspath(d))
    with open(os.path.join(base, "allreduce.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "what", "bytes", "time_us_out_of_place", "time_us_in_place", "wrong"])
        for a in arms:
            for s in sizes:
                if s in data[a]:
                    t1, t2, wr = data[a][s]
                    w.writerow([a, WHAT.get(a, a), s, t1, t2, wr])
    lines = ["Time per operation in µs (out-of-place, then in-place), nccl-tests, 10 warm-up and 50 timed iterations.", ""]
    lines.append("| Bytes | " + " | ".join(f"`{a}`" for a in arms) + " |")
    lines.append("|---:|" + "---:|" * len(arms))
    for s in sizes:
        cells = []
        for a in arms:
            v = data[a].get(s)
            cells.append(f"{v[0]:.2f} / {v[1]:.2f}" if v else "")
        lines.append(f"| {s:,} | " + " | ".join(cells) + " |")
    lines += ["", "| Arm | What | Wrong values |", "|---|---|---:|"]
    for a in arms:
        lines.append(f"| `{a}` | {WHAT.get(a, a)} | {sum(v[2] for v in data[a].values())} |")
    open(os.path.join(base, "allreduce.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
