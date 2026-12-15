#!/usr/bin/env python3
"""gdb_summary.py GDB_LOG: group the gdb log's allocation hits (== <kind> <bytes>, then a backtrace) by the first frame
that is not glibc's allocator, libstdc++ or the CUDA libraries, and print MiB, hit count and that frame (plus the first
CUDA-library frame when the call came from inside one)."""
import collections, re, sys
txt = open(sys.argv[1], errors="replace").read()
SKIP = ("libc.so", "libstdc++", "ld-linux", "__mmap", "mmap64", "sysmalloc", "_int_malloc", "malloc", "operator new",
        "_dl_", "dl-", "__libc", "posix_memalign", "aligned_alloc", "_int_memalign", "_mid_memalign", "realloc", "calloc")
agg = collections.defaultdict(lambda: [0, 0])
for b in re.split(r"\n(?=== )", txt):
    m = re.match(r"== (\S+) (\d+) bytes", b)
    if not m:
        continue
    kind, size = m.group(1), int(m.group(2))
    who, via = "?", ""
    for line in b.splitlines()[1:]:
        if not line.startswith("#"):
            continue
        fm = re.match(r"#\d+\s+(?:0x[0-9a-f]+ in )?(.+?) \(", line)
        fn = fm.group(1) if fm else line
        lib = re.search(r" from (\S+)", line)
        lib = lib.group(1).rsplit("/", 1)[-1] if lib else ""
        if any(s in line for s in SKIP) and "strata" not in fn:
            continue
        if any(x in lib for x in ("libcuda", "libcudart", "libcublas", "libnvidia")):
            via = via or lib.split(".so")[0]
            continue
        who = fn[:120]
        break
    key = (kind, who, via)
    agg[key][0] += 1
    agg[key][1] += size
tot = sum(v[1] for v in agg.values())
print(f"{tot / 1048576:.0f} MiB in {sum(v[0] for v in agg.values())} hits")
for (kind, who, via), (n, s) in sorted(agg.items(), key=lambda kv: -kv[1][1])[:40]:
    print(f"{s / 1048576:8.0f} MiB {n:4d}x {kind:14s} {who}" + (f"   (inside {via})" if via else ""))
