- **harness: infrastructure: GO** — 48 of 48 attempts finished without an infrastructure failure; 0 tries re-run (none), 0 attempts given up
- **harness: proxy rows: NO-GO** — 288 requests logged; attempts with a row count different from pi's replies: pre/bugfix-javascript-complex-numbers/a1/t1 (34 rows / 33 replies); rows without timings: 1
- **harness: first token vs prefill: GO** — proxy first token minus server prefill: median 0.06 s, p90 0.13 s (limit 0.5 s + round trip 0.30 s; includes the per-request fixed cost before prefill)
- **tool calls: GO** — malformed 0 of 268 calls (0.0 %: unknown tool 0, invalid arguments 0, markup in text 0); calls inside the reasoning 0
- **cache: GO** — turns ≥ 2: median cache hit 97.1 %, min 42.9 %; cache paths exact 239, older checkpoint 0, unknown 1
- **memory: NO-GO** — lowest MemAvailable 253 MB; swap used 0 → 834 MB
- server log server-mbd.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 68 requests (0 same size, 0 changed)
- server log server-mbd2.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 62 requests (0 same size, 0 changed)
- server log server-pre.log: backend sampling off 0, checkpoint restored 10, checkpoint created 0, checkpoint erased 2, full re-processing 1, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 92 requests (0 same size, 0 changed)
- server log server-pre2.log: backend sampling off 0, checkpoint restored 11, checkpoint created 0, checkpoint erased 0, full re-processing 0, screened head 0, NaN / inf 0, watchdog kill 0, graph reallocations 0 of 65 requests (0 same size, 0 changed)

**Overall: NO-GO**
