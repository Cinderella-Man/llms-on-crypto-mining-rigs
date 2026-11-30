12 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mbdnew | 12 | 100.0 % | 1.3, 2.7 | 21 / 73 / 0 / 2 | 5.0 | 3314 | 87.8 % | 2.64 | 0/60 | 0 | 39762 | 0 (0; 0.0 of 252.5) | 19.45 (bugfix-python-affine-cipher, 1) | 397.5 (33122) | 15.49 | 328.8 / 388.0 / 302.0 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
