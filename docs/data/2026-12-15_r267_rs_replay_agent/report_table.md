48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 | 100.0 % | 1.3, 3.8 | 20 / 102 / 0 / 2 | 5.0 | 3041 | 89.0 % | 2.76 | 0/60 | 0 | 36494 | 0 (0; 0.0 of 245.5) | 20.53 (bugfix-python-affine-cipher, 1) | 516.3 (43026) | 14.37 | 334.7 / 388.7 / 306.8 |
| pre2 | 12 | 100.0 % | 1.2, 2.2 | 20 / 78 / 0 / 2 | 5.0 | 3155 | 87.6 % | 2.52 | 0/61 | 0 | 37860 | 0 (0; 0.0 of 244.3) | 19.96 (bugfix-python-affine-cipher, 1) | 422.7 (35228) | 15.95 | 335.4 / 393.0 / 307.4 |
| rsr | 12 | 100.0 % | 1.2, 2.1 | 21 / 70 / 0 / 2 | 5.0 | 3282 | 87.4 % | 2.85 | 0/60 | 0 | 39378 | 102 (1; 2.4 of 255.0) | 20.49 (bugfix-python-affine-cipher, 1) | 394.9 (32911) | 16.10 | 335.3 / 395.4 / 307.8 |
| rsr2 | 12 | 100.0 % | 1.6, 2.8 | 21 / 80 / 0 / 2 | 5.0 | 3182 | 88.0 % | 3.15 | 0/61 | 0 | 38188 | 0 (0; 0.0 of 254.3) | 20.39 (bugfix-python-affine-cipher, 1) | 431.7 (35975) | 15.40 | 335.5 / 392.3 / 307.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
