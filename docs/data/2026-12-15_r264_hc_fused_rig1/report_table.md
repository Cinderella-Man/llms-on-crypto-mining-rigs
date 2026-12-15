48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| hcf | 12 | 100.0 % | 1.3, 2.3 | 20 / 59 / 0 / 2 | 5.0 | 3041 | 87.3 % | 2.54 | 0/58 | 0 | 36496 | 0 (0; 0.0 of 237.1) | 20.11 (bugfix-python-affine-cipher, 1) | 342.8 (28564) | 17.48 | 336.6 / 392.2 / 308.9 |
| hcf2 | 12 | 100.0 % | 1.2, 3.0 | 21 / 75 / 0 / 2 | 5.0 | 3092 | 88.6 % | 2.65 | 0/65 | 0 | 37104 | 0 (0; 0.0 of 253.0) | 19.86 (bugfix-python-affine-cipher, 1) | 413.3 (34440) | 16.47 | 336.2 / 391.2 / 310.1 |
| pre | 12 | 100.0 % | 1.2, 2.6 | 22 / 65 / 0 / 2 | 5.0 | 3358 | 87.8 % | 2.84 | 0/64 | 0 | 40299 | 0 (0; 0.0 of 258.4) | 19.75 (bugfix-python-affine-cipher, 1) | 375.9 (31326) | 16.75 | 336.5 / 394.4 / 310.1 |
| pre2 | 12 | 100.0 % | 1.2, 2.6 | 21 / 69 / 0 / 2 | 5.0 | 3160 | 88.0 % | 2.52 | 0/59 | 0 | 37922 | 0 (0; 0.0 of 246.6) | 19.67 (bugfix-python-affine-cipher, 1) | 386.4 (32200) | 16.09 | 336.4 / 393.7 / 309.6 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
