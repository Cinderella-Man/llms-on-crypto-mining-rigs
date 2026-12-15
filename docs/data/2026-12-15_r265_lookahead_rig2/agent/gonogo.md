- **harness: infrastructure: GO** — 48 of 48 attempts finished without an infrastructure failure; 0 tries re-run (none), 0 attempts given up
- **harness: proxy rows: NO-GO** — 252 requests logged; attempts with a row count different from pi's replies: pre/bugfix-python-scale-generator/a1/t1 (2 rows / 1 replies); rows without timings: 1
- **harness: first token vs prefill: GO** — proxy first token minus server prefill: median 0.05 s, p90 0.09 s (limit 0.5 s + round trip 0.30 s; includes the per-request fixed cost before prefill)
- **tool calls: GO** — malformed 0 of 234 calls (0.0 %: unknown tool 0, invalid arguments 0, markup in text 0); calls inside the reasoning 0
- **cache: GO** — turns ≥ 2: median cache hit 97.3 %, min 42.9 %; cache paths exact 203, older checkpoint 0, unknown 1
- **memory: NO-GO** — lowest MemAvailable 204 MB; swap used 23 → 1061 MB
- server log server-la5.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 68 requests (0 same size, 0 changed)
- server log server-la52.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 64 requests (0 same size, 0 changed)
- server log server-pre.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 58 requests (0 same size, 0 changed)
- server log server-pre2.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 61 requests (0 same size, 0 changed)

**Overall: NO-GO**
