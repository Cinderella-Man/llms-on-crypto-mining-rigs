- **harness: infrastructure: GO** — 12 of 12 attempts finished without an infrastructure failure; 0 tries re-run (none), 0 attempts given up
- **harness: proxy rows: NO-GO** — 66 requests logged; attempts with a row count different from pi's replies: o5ref/bugfix-javascript-variable-length-quantity/a1/t1 (9 rows / 8 replies); rows without timings: 1
- **harness: first token vs prefill: GO** — proxy first token minus server prefill: median 0.07 s, p90 0.11 s (limit 0.5 s + round trip 0.30 s; includes the per-request fixed cost before prefill)
- **tool calls: GO** — malformed 0 of 66 calls (0.0 %: unknown tool 0, invalid arguments 0, markup in text 0); calls inside the reasoning 0
- **cache: GO** — turns ≥ 2: median cache hit 96.7 %, min 44.6 %; cache paths exact 53, older checkpoint 0, unknown 1
- **memory: NO-GO** — lowest MemAvailable 1178 MB; swap used 38 → 353 MB
- server log server-o5ref.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 65 requests (0 same size, 0 changed)

**Overall: NO-GO**
