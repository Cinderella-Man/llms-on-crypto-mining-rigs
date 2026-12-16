48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fast | 12 | 100.0 % | 1.4, 4.8 | 22 / 125 / 0 / 2 | 6.5 | 3203 | 90.1 % | 2.91 | 0/71 | 0 | 38436 | 0 (0; 0.0 of 261.6) | 19.63 (bugfix-python-affine-cipher, 1) | 614.5 (51206) | 14.29 | 335.0 / 390.9 / 308.7 |
| fast2 | 12 | 100.0 % | 1.2, 2.2 | 20 / 66 / 0 / 2 | 5.0 | 3249 | 87.7 % | 2.53 | 0/61 | 0 | 38992 | 0 (0; 0.0 of 239.4) | 19.52 (bugfix-python-affine-cipher, 1) | 372.5 (31043) | 16.15 | 335.5 / 395.4 / 307.9 |
| pre | 12 | 100.0 % | 1.2, 2.2 | 20 / 58 / 0 / 2 | 5.0 | 3086 | 87.5 % | 2.78 | 0/59 | 0 | 37037 | 0 (0; 0.0 of 236.8) | 19.50 (bugfix-python-affine-cipher, 1) | 336.6 (28046) | 17.27 | 335.1 / 390.6 / 308.7 |
| pre2 | 12 | 100.0 % | 1.2, 2.5 | 20 / 63 / 0 / 2 | 5.0 | 3234 | 87.0 % | 2.90 | 0/59 | 0 | 38812 | 0 (0; 0.0 of 244.2) | 19.33 (bugfix-python-affine-cipher, 1) | 360.2 (30018) | 16.92 | 335.0 / 393.5 / 308.5 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
