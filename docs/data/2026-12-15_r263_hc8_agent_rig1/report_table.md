48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hc8 | 12 | 100.0 % | 1.2, 2.4 | 19 / 66 / 0 / 2 | 5.0 | 3092 | 86.7 % | 3.06 | 0/61 | 0 | 37108 | 0 (0; 0.0 of 232.0) | 19.71 (bugfix-python-affine-cipher, 1) | 366.6 (30554) | 17.63 | 334.7 / 396.9 / 310.8 |
| hc82 | 12 | 100.0 % | 1.4, 3.9 | 21 / 89 / 0 / 2 | 5.0 | 3385 | 87.9 % | 2.62 | 0/68 | 0 | 40619 | 0 (0; 0.0 of 249.9) | 19.66 (bugfix-python-affine-cipher, 1) | 474.3 (39526) | 16.54 | 336.9 / 399.6 / 311.3 |
| pre | 12 | 100.0 % | 1.2, 2.2 | 22 / 70 / 0 / 5 | 5.0 | 3367 | 87.5 % | 2.90 | 0/63 | 0 | 40406 | 0 (0; 0.0 of 260.0) | 20.45 (bugfix-python-affine-cipher, 1) | 409.9 (34157) | 16.82 | 336.0 / 390.0 / 294.6 |
| pre2 | 12 | 100.0 % | 1.3, 4.9 | 31 / 95 / 1 / 3 | 5.0 | 4660 | 87.8 % | 2.63 | 0/84 | 0 | 55914 | 0 (0; 0.0 of 373.8) | 20.04 (bugfix-python-affine-cipher, 1) | 551.5 (45958) | 17.48 | 338.1 / 397.8 / 299.1 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
