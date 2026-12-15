48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| la5 | 12 | 100.0 % | 1.3, 2.8 | 21 / 71 / 0 / 2 | 5.0 | 3203 | 88.5 % | 2.43 | 0/64 | 0 | 38434 | 0 (0; 0.0 of 257.1) | 19.96 (bugfix-python-affine-cipher, 1) | 408.9 (34074) | 16.15 | 345.5 / 393.3 / 311.7 |
| la52 | 12 | 100.0 % | 0.9, 3.3 | 20 / 63 / 0 / 2 | 5.0 | 3158 | 87.5 % | 2.49 | 0/59 | 0 | 37895 | 0 (0; 0.0 of 245.4) | 20.16 (bugfix-python-affine-cipher, 1) | 374.4 (31198) | 17.27 | 348.0 / 397.1 / 314.4 |
| pre | 12 | 91.7 % | 1.1, 5.0 | 20 / 62 / 59 / 2 | 5.0 | 3088 | 84.6 % | 2.97 | 0/55 | 1 | 37058 | 0 (0; 0.0 of 235.9) | 19.78 (bugfix-python-affine-cipher, 1) | 593.9 (49492) | 27.27 | 337.4 / 396.1 / 310.0 |
| pre2 | 12 | 100.0 % | 1.3, 1.9 | 20 / 52 / 0 / 2 | 5.0 | 3050 | 86.9 % | 3.25 | 0/56 | 0 | 36596 | 0 (0; 0.0 of 242.4) | 20.08 (bugfix-python-affine-cipher, 1) | 321.0 (26751) | 17.75 | 339.6 / 395.4 / 312.3 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
