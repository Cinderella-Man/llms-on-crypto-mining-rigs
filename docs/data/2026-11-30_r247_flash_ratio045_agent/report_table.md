48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c05 | 12 | 100.0 % | 1.4, 2.2 | 21 / 92 / 0 / 2 | 5.0 | 3276 | 87.4 % | 3.27 | 0/57 | 0 | 39317 | 0 (0; 0.0 of 252.8) | 19.90 (bugfix-python-affine-cipher, 1) | 480.6 (40050) | 14.97 | 334.8 / 393.5 / 307.5 |
| c052 | 12 | 100.0 % | 1.4, 4.6 | 22 / 122 / 0 / 2 | 5.5 | 3391 | 88.8 % | 2.51 | 0/64 | 0 | 40693 | 0 (0; 0.0 of 266.2) | 19.80 (bugfix-python-affine-cipher, 1) | 600.3 (50026) | 14.52 | 331.7 / 389.8 / 304.6 |
| pre | 12 | 100.0 % | 1.0, 3.0 | 20 / 92 / 0 / 2 | 5.0 | 2927 | 88.9 % | 2.85 | 0/61 | 0 | 35120 | 0 (0; 0.0 of 237.8) | 19.67 (bugfix-python-affine-cipher, 1) | 473.3 (39439) | 15.02 | 334.4 / 388.6 / 307.0 |
| pre2 | 12 | 91.7 % | 1.6, 4.6 | 32 / 122 / 1 / 2 | 5.0 | 4808 | 89.3 % | 2.48 | 0/101 | 1 | 57701 | 0 (0; 0.0 of 388.6) | 19.75 (bugfix-python-affine-cipher, 1) | 658.9 (54909) | 15.96 | 334.2 / 391.7 / 307.6 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
