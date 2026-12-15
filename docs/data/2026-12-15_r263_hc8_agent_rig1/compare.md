48 scored attempts, arms pre, hc8, pre2, hc82; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | hc8: result, min, turns, tool calls | pre2: result, min, turns, tool calls | hc82: result, min, turns, tool calls | time pre / hc8 | time pre / pre2 | time pre / hc82 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.2, 7, 7 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | 1.39× | 1.25× | 1.26× |
| bugfix-javascript-space-age | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 1.05× | 1.18× | 1.04× |
| bugfix-python-phone-number | pass, 1.1, 6, 6 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | pass, 1.3, 6, 6 / 0 / 0 | pass, 1.0, 6, 6 / 0 / 0 | 1.06× | 0.91× | 1.09× |
| bugfix-javascript-triangle | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | 1.20× | 1.03× | 1.20× |
| bugfix-python-variable-length-quantity | pass, 1.2, 5, 5 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 1.3, 6, 6 / 0 / 0 | pass, 3.9, 5, 6 / 0 / 0 | 0.84× | 0.91× | 0.30× |
| bugfix-javascript-phone-number | pass, 1.0, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.6, 4, 4 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 1.06× | 1.63× | 1.09× |
| bugfix-python-list-ops | pass, 1.9, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | pass, 2.1, 6, 6 / 0 / 0 | 1.04× | 1.57× | 0.90× |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 4, 3 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 1.01× | 0.81× | 0.81× |
| bugfix-python-scale-generator | pass, 1.6, 5, 5 / 0 / 0 | pass, 2.4, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | pass, 4.3, 9, 9 / 1 / 0 | 0.65× | 0.85× | 0.37× |
| bugfix-javascript-complex-numbers | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 6, 5 / 0 / 0 | pass, 9.2, 30, 30 / 3 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 0.94× | 0.08× | 0.85× |
| bugfix-python-pig-latin | pass, 2.1, 6, 6 / 0 / 0 | pass, 3.7, 9, 9 / 2 / 0 | pass, 1.7, 5, 4 / 0 / 0 | pass, 2.8, 9, 9 / 0 / 0 | 0.56× | 1.27× | 0.76× |
| bugfix-javascript-variable-length-quantity | pass, 5.4, 8, 8 / 1 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 4.9, 6, 6 / 0 / 0 | pass, 2.7, 5, 5 / 0 / 0 | 3.24× | 1.11× | 1.98× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 19.4 | 1.2 | 3.24, 8.77 | 155 | 29.1 | 63 / 1 / 0 | 0 | 40406 (3367) | 0 (0; 0.0 of 260.0) | 20.45 (bugfix-python-affine-cipher, 1) | 409.9 (34157) | 16.82 | 336.0 / 390.0 / 294.6 |
| hc8 | 12 / 12 | 17.4 | 1.2 | 2.62, 8.28 | 160 | 26.4 | 61 / 2 / 0 | 0 | 37108 (3092) | 0 (0; 0.0 of 232.0) | 19.71 (bugfix-python-affine-cipher, 1) | 366.6 (30554) | 17.63 | 334.7 / 396.9 / 310.8 |
| pre2 | 12 / 12 | 26.0 | 1.3 | 3.30, 9.32 | 150 | 27.7 | 84 / 3 / 0 | 0 | 55914 (4660) | 0 (0; 0.0 of 373.8) | 20.04 (bugfix-python-affine-cipher, 1) | 551.5 (45958) | 17.48 | 338.1 / 397.8 / 299.1 |
| hc82 | 12 / 12 | 22.6 | 1.4 | 2.26, 8.33 | 163 | 26.7 | 68 / 1 / 0 | 0 | 40619 (3385) | 0 (0; 0.0 of 249.9) | 19.66 (bugfix-python-affine-cipher, 1) | 474.3 (39526) | 16.54 | 336.9 / 399.6 / 311.3 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- hc8 against pre: 17.4 against 19.4 minutes in all (1.12× faster), per task 1.06× (geometric mean, range 0.56–3.24); passed 12 against 12
- pre2 against pre: 26.0 against 19.4 minutes in all (0.75× faster), per task 0.89× (geometric mean, range 0.08–1.63); passed 12 against 12
- hc82 against pre: 22.6 against 19.4 minutes in all (0.86× faster), per task 0.87× (geometric mean, range 0.30–1.98); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 67 requests (0 same size, 0 changed)
- hc8: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 88 requests (0 same size, 0 changed)
- hc82: graph reallocations 0 of 70 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | hc8: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | hc82: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 4.99, 789 | 12, 4.59, 789 | 12, 5.11, 809 | 12, 4.57, 789 |
| 2 | 12, 8.56, 1726 | 12, 8.09, 1458 | 12, 8.22, 1442 | 12, 8.15, 1474 |
| 3 | 12, 3.09, 333 | 12, 2.70, 346 | 12, 2.87, 346 | 12, 3.04, 375 |
| 4 | 12, 1.07, 31 | 12, 0.89, 32 | 12, 1.08, 30 | 12, 0.92, 32 |
| 5 | 12, 1.75, 88 | 11, 1.63, 112 | 11, 1.75, 118 | 12, 1.54, 84 |
| 6 | 4, 1.95, 175 | 2, 1.45, 101 | 5, 1.85, 117 | 4, 1.52, 98 |
| 7 | 2, 3.66, 460 | 1, 1.95, 193 | 1, 7.53, 1267 | 2, 1.16, 48 |
| 8 | 1, 1.80, 99 | 1, 0.94, 32 | 1, 10.30, 1749 | 2, 0.94, 32 |
| 9 | 0, —, — | 1, 1.91, 177 | 1, 7.09, 1160 | 2, 2.50, 304 |
| 10 | 0, —, — | 0, —, — | 1, 2.53, 324 | 0, —, — |
| 11 | 0, —, — | 0, —, — | 1, 1.73, 79 | 0, —, — |
| 12 | 0, —, — | 0, —, — | 1, 7.46, 1113 | 0, —, — |
| 13 | 0, —, — | 0, —, — | 1, 3.30, 348 | 0, —, — |
| 14 | 0, —, — | 0, —, — | 1, 0.90, 19 | 0, —, — |
| 15 | 0, —, — | 0, —, — | 1, 3.60, 450 | 0, —, — |
| 16 | 0, —, — | 0, —, — | 1, 3.38, 391 | 0, —, — |
| 17 | 0, —, — | 0, —, — | 1, 1.08, 26 | 0, —, — |
| 18 | 0, —, — | 0, —, — | 1, 0.89, 19 | 0, —, — |
| 19 | 0, —, — | 0, —, — | 1, 1.44, 45 | 0, —, — |
| 20 | 0, —, — | 0, —, — | 1, 5.02, 681 | 0, —, — |
| 21 | 0, —, — | 0, —, — | 1, 8.56, 1309 | 0, —, — |
| 22 | 0, —, — | 0, —, — | 1, 1.04, 26 | 0, —, — |
| 23 | 0, —, — | 0, —, — | 1, 7.01, 1133 | 0, —, — |
| 24 | 0, —, — | 0, —, — | 1, 13.12, 1682 | 0, —, — |
| 25 | 0, —, — | 0, —, — | 1, 13.88, 1591 | 0, —, — |
| 26 | 0, —, — | 0, —, — | 1, 4.33, 601 | 0, —, — |
| 27 | 0, —, — | 0, —, — | 1, 4.23, 602 | 0, —, — |
| 28 | 0, —, — | 0, —, — | 1, 1.24, 32 | 0, —, — |
| 29 | 0, —, — | 0, —, — | 1, 3.63, 450 | 0, —, — |
| 30 | 0, —, — | 0, —, — | 1, 1.86, 90 | 0, —, — |
