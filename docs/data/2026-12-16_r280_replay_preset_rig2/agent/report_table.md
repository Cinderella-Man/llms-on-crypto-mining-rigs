48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 | 100.0 % | 1.3, 2.5 | 20 / 86 / 0 / 2 | 5.0 | 3252 | 87.6 % | 2.43 | 0/61 | 0 | 39023 | 130 (1; 2.0 of 242.7) | 19.73 (bugfix-python-affine-cipher, 1) | 449.2 (37431) | 15.00 | 332.4 / 390.3 / 305.2 |
| ref2 | 12 | 100.0 % | 1.1, 3.8 | 21 / 72 / 0 / 2 | 5.0 | 3305 | 88.1 % | 2.86 | 0/64 | 0 | 39656 | 0 (0; 0.0 of 246.8) | 19.34 (bugfix-python-affine-cipher, 1) | 397.3 (33110) | 16.06 | 332.1 / 390.6 / 304.8 |
| rp | 12 | 100.0 % | 1.1, 1.7 | 20 / 49 / 0 / 2 | 5.0 | 3234 | 86.9 % | 3.13 | 0/58 | 0 | 38808 | 0 (0; 0.0 of 245.8) | 19.94 (bugfix-python-affine-cipher, 1) | 302.8 (25233) | 17.63 | 332.8 / 390.1 / 305.0 |
| rp2 | 12 | 91.7 % | 1.0, 12.0 | 20 / 158 / 2 / 2 | 5.0 | 2964 | 86.8 % | 2.86 | 0/59 | 1 | 35572 | 0 (0; 0.0 of 237.3) | 19.79 (bugfix-python-affine-cipher, 1) | 739.6 (61636) | 13.40 | 330.7 / 386.8 / 303.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
