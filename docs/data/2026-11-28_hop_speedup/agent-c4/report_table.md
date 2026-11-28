48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c4 | 12 | 100.0 % | 1.4, 3.7 | 22 / 86 / 0 / 2 | 5.0 | 3423 | 88.3 % | 3.15 | 0/63 | 0 | 41071 | 0 (0; 0.0 of 262.3) | 19.69 (bugfix-python-affine-cipher, 1) | 456.0 (38000) | 15.04 | 331.1 / 389.2 / 304.6 |
| c42 | 12 | 100.0 % | 1.4, 4.6 | 22 / 95 / 0 / 2 | 5.0 | 3424 | 88.0 % | 2.88 | 0/60 | 0 | 41085 | 0 (0; 0.0 of 262.6) | 19.48 (bugfix-python-affine-cipher, 1) | 489.8 (40815) | 14.71 | 330.0 / 388.8 / 303.6 |
| pre | 12 | 100.0 % | 1.5, 2.2 | 21 / 63 / 0 / 2 | 5.5 | 3340 | 87.4 % | 2.50 | 0/62 | 0 | 40086 | 0 (0; 0.0 of 250.8) | 19.70 (bugfix-python-affine-cipher, 1) | 359.9 (29991) | 16.63 | 331.0 / 391.1 / 305.6 |
| pre2 | 12 | 100.0 % | 1.3, 3.8 | 21 / 76 / 0 / 2 | 5.0 | 3330 | 87.5 % | 3.22 | 0/58 | 0 | 39961 | 0 (0; 0.0 of 253.3) | 19.62 (bugfix-python-affine-cipher, 1) | 414.0 (34497) | 15.72 | 330.9 / 389.4 / 303.5 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
