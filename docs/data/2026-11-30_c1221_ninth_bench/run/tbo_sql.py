#!/usr/bin/env python3
"""Turn test-backend-ops `--output sql` (its only format with every field: passed, time_us, n_runs ...) into a TSV with
one row a result. With --summary, print instead how many test-mode results passed and which did not.

Usage: python3 -I tbo_sql.py <output.sql> > results.tsv
       python3 -I tbo_sql.py --summary <output.sql>
"""
import re
import sys

ROW = re.compile(r"^INSERT INTO test_backend_ops \((.*)\) VALUES \((.*)\);$")

summary = sys.argv[1] == "--summary"
path = sys.argv[2] if summary else sys.argv[1]
rows, fields = [], None
for line in open(path, encoding="utf-8", errors="replace"):
    m = ROW.match(line.strip())
    if not m:
        continue
    fields = [f.strip() for f in m.group(1).split(",")]
    vals = m.group(2)[1:-1].split("', '")
    assert len(vals) == len(fields), line
    rows.append(dict(zip(fields, vals)))

if summary:
    tests = [r for r in rows if r["test_mode"] == "test"]
    ok = [r for r in tests if r["passed"] == "1"]
    bad = [f"{r['op_name']}({r['op_params']}): {r['error_message'] or 'not supported'}" for r in tests
           if r["passed"] != "1"]
    print(f"{len(ok)} of {len(tests)} pass" + ("" if not bad else "; not passed:\n  " + "\n  ".join(bad)))
else:
    if fields:
        print("\t".join(fields))
    for r in rows:
        print("\t".join(r[f] for f in fields))
