48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| new | 12 | 100.0 % | 1.5, 6.6 | 32 / 128 / 0 / 2 | 5.0 | 3023 | 87.4 % | 6.60 | 0/70 | 0 | 36275 | 0 (0; 0.0 of 387.1) | 27.87 (bugfix-python-affine-cipher, 1) | 686.2 (57179) | 23.68 | 352.5 / 346.2 / 310.5 |
| new2 | 12 | 100.0 % | 1.8, 3.6 | 31 / 84 / 1 / 2 | 5.0 | 3022 | 86.7 % | 6.63 | 0/67 | 0 | 36270 | 0 (0; 0.0 of 377.6) | 28.02 (bugfix-python-affine-cipher, 1) | 498.2 (41516) | 25.88 | 352.0 / 345.0 / 307.8 |
| ref | 12 | 100.0 % | 1.4, 3.0 | 31 / 91 / 1 / 2 | 5.0 | 3039 | 86.7 % | 6.26 | 0/66 | 0 | 36463 | 0 (0; 0.0 of 372.2) | 27.72 (bugfix-python-affine-cipher, 1) | 520.7 (43389) | 25.97 | 350.9 / 346.8 / 309.8 |
| ref2 | 12 | 100.0 % | 1.7, 3.8 | 31 / 95 / 0 / 2 | 5.0 | 3001 | 86.5 % | 6.28 | 0/62 | 0 | 36012 | 0 (0; 0.0 of 366.3) | 27.78 (bugfix-python-affine-cipher, 1) | 540.3 (45029) | 25.57 | 352.2 / 345.8 / 309.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
