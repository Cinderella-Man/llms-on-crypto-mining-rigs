"""Per-boundary hop times from GGML_CUDA_HOP_TIMING_FILE CSVs (columns src, dst, bytes, path, host_ns, src_done_ns,
dst_go_ns; every stamp already on the host's clock through each card's calibration). A hop's time here is the source
card's stamp after the producing kernels to the destination card's stamp after the copy, so each value carries the
error of two cards' clock offsets; the sum over a whole pass's boundaries keeps only the first and the last card's.
Usage: python3 -I hop_timing_table.py <bytes of the hop to select> <csv> [<csv> ...]
e.g. 43520 for a four-token verify pass with Q8_0 hops (10,880 B a token), 163840 with F32 hops."""
import csv
import statistics
import sys
from collections import defaultdict


def main():
    size = int(sys.argv[1])
    print(f"Hops of {size:,} B: median µs per boundary (count), and the sum of the medians over all boundaries.")
    print()
    rows_out = []
    bounds = set()
    for path in sys.argv[2:]:
        by = defaultdict(list)
        for r in csv.DictReader(open(path, encoding="utf-8")):
            if int(r["bytes"]) == size:
                by[(int(r["src"]), int(r["dst"]))].append((int(r["dst_go_ns"]) - int(r["src_done_ns"])) / 1000.0)
        med = {b: (statistics.median(v), len(v)) for b, v in by.items()}
        bounds |= set(med)
        rows_out.append((path.rsplit("/", 1)[-1], med))
    bounds = sorted(bounds)
    print("| File | " + " | ".join(f"{a}→{b}" for a, b in bounds) + " | Sum |")
    print("|---|" + "---:|" * (len(bounds) + 1))
    for name, med in rows_out:
        cells = [f"{med[b][0]:.1f} ({med[b][1]})" if b in med else "" for b in bounds]
        total = sum(m for m, _ in med.values())
        print(f"| {name} | " + " | ".join(cells) + f" | {total:.1f} |")


if __name__ == "__main__":
    main()
