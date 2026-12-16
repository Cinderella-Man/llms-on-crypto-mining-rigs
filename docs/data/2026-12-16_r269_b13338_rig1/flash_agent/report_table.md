48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| new | 12 | 100.0 % | 1.1, 3.7 | 21 / 88 / 0 / 2 | 5.0 | 3214 | 87.9 % | 3.24 | 0/64 | 0 | 38569 | 0 (0; 0.0 of 249.9) | 19.81 (bugfix-python-affine-cipher, 1) | 460.3 (38358) | 15.77 | 331.9 / 388.9 / 304.7 |
| new2 | 12 | 100.0 % | 1.5, 3.6 | 20 / 100 / 0 / 2 | 5.0 | 3013 | 89.0 % | 2.84 | 0/62 | 0 | 36155 | 330 (2; 4.9 of 238.9) | 19.61 (bugfix-python-affine-cipher, 1) | 504.6 (42053) | 14.74 | 332.5 / 386.5 / 305.4 |
| ref | 12 | 100.0 % | 1.3, 4.0 | 21 / 78 / 0 / 2 | 5.0 | 3310 | 87.6 % | 2.61 | 0/64 | 0 | 39720 | 0 (0; 0.0 of 256.5) | 20.16 (bugfix-python-affine-cipher, 1) | 421.7 (35143) | 16.11 | 331.7 / 387.0 / 305.2 |
| ref2 | 12 | 100.0 % | 1.1, 2.1 | 21 / 54 / 0 / 2 | 5.0 | 3319 | 86.7 % | 2.39 | 0/62 | 0 | 39831 | 0 (0; 0.0 of 252.1) | 20.07 (bugfix-python-affine-cipher, 1) | 326.9 (27242) | 17.51 | 332.3 / 389.4 / 305.9 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
