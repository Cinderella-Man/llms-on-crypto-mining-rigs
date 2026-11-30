48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mbd | 12 | 100.0 % | 1.4, 2.6 | 21 / 73 / 0 / 2 | 5.0 | 3333 | 88.2 % | 2.47 | 0/65 | 0 | 39994 | 0 (0; 0.0 of 255.5) | 19.55 (bugfix-python-affine-cipher, 1) | 407.1 (33924) | 15.76 | 335.3 / 392.9 / 307.4 |
| mbd2 | 12 | 100.0 % | 0.9, 2.1 | 19 / 54 / 0 / 2 | 5.0 | 2936 | 87.1 % | 2.87 | 0/57 | 0 | 35235 | 0 (0; 0.0 of 232.0) | 19.46 (bugfix-python-affine-cipher, 1) | 319.7 (26639) | 17.20 | 336.4 / 392.2 / 309.2 |
| pre | 12 | 91.7 % | 1.2, 11.4 | 30 / 141 / 3 / 3 | 5.0 | 4528 | 88.2 % | 2.52 | 0/87 | 1 | 54338 | 0 (0; 0.0 of 360.7) | 20.20 (bugfix-python-affine-cipher, 1) | 728.8 (60734) | 15.80 | 332.4 / 390.7 / 299.3 |
| pre2 | 12 | 100.0 % | 1.2, 2.5 | 20 / 62 / 0 / 2 | 5.0 | 3030 | 88.0 % | 2.88 | 0/59 | 0 | 36366 | 0 (0; 0.0 of 243.2) | 19.84 (bugfix-python-affine-cipher, 1) | 355.1 (29588) | 16.48 | 336.0 / 390.8 / 308.5 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
