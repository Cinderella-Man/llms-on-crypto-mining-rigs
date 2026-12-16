48 scored attempts -> res/attempts.csv; 0 infrastructure tries re-run, 0 attempts given up

| arm | attempts | pass@1 | minutes per task (median, p90) | prefill / decode / fixed / other (s, mean) | turns (median) | prompt tokens processed per task | cache hit | TTFT p50 s | malformed calls | runaways | prompt tokens read | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 | 100.0 % | 1.3, 4.6 | 19 / 95 / 0 / 2 | 5.0 | 2859 | 88.3 % | 2.77 | 0/59 | 0 | 34313 | 0 (0; 0.0 of 229.9) | 19.71 (bugfix-python-affine-cipher, 1) | 482.4 (40202) | 15.38 | 335.4 / 389.9 / 308.2 |
| ref2 | 12 | 100.0 % | 1.1, 4.5 | 20 / 85 / 0 / 2 | 5.0 | 3098 | 88.3 % | 2.42 | 0/58 | 0 | 37177 | 0 (0; 0.0 of 234.7) | 19.22 (bugfix-python-affine-cipher, 1) | 446.6 (37214) | 15.15 | 336.2 / 392.8 / 309.8 |
| short | 12 | 100.0 % | 1.3, 2.6 | 21 / 66 / 0 / 2 | 6.0 | 3253 | 88.9 % | 2.59 | 0/71 | 0 | 39032 | 0 (0; 0.0 of 257.8) | 19.61 (bugfix-python-affine-cipher, 1) | 380.6 (31720) | 17.22 | 336.0 / 391.6 / 309.2 |
| short2 | 12 | 100.0 % | 1.3, 4.3 | 21 / 85 / 0 / 2 | 5.0 | 3106 | 88.5 % | 2.71 | 0/68 | 0 | 37277 | 225 (1; 2.2 of 248.1) | 19.71 (bugfix-python-affine-cipher, 1) | 445.8 (37147) | 15.21 | 331.5 / 383.6 / 304.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).
