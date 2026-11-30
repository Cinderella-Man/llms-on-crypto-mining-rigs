48 scored attempts, arms pre, c05, pre2, c052; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | c05: result, min, turns, tool calls | pre2: result, min, turns, tool calls | c052: result, min, turns, tool calls | time pre / c05 | time pre / pre2 | time pre / c052 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 3.0, 7, 7 / 0 / 0 | pass, 2.2, 5, 4 / 0 / 0 | pass, 2.8, 11, 11 / 1 / 0 | pass, 2.7, 9, 9 / 0 / 0 | 1.39× | 1.07× | 1.10× |
| bugfix-javascript-space-age | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.1, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | 0.89× | 0.57× | 0.96× |
| bugfix-python-phone-number | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | 0.93× | 0.95× | 1.12× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.93× | 1.01× | 0.98× |
| bugfix-python-variable-length-quantity | pass, 1.4, 7, 7 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 2.6, 5, 5 / 0 / 0 | pass, 4.6, 5, 5 / 0 / 0 | 0.84× | 0.55× | 0.31× |
| bugfix-javascript-phone-number | pass, 0.9, 5, 4 / 0 / 0 | pass, 1.2, 6, 5 / 0 / 0 | pass, 1.2, 7, 6 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 0.72× | 0.73× | 0.93× |
| bugfix-python-list-ops | pass, 1.1, 5, 5 / 0 / 0 | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.4, 6, 5 / 0 / 0 | 0.88× | 0.74× | 0.79× |
| bugfix-javascript-grade-school | pass, 0.9, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.33× | 1.11× | 1.22× |
| bugfix-python-scale-generator | pass, 8.7, 7, 7 / 0 / 0 | pass, 2.2, 5, 5 / 0 / 0 | pass, 2.0, 5, 5 / 0 / 0 | pass, 2.9, 6, 6 / 0 / 0 | 3.92× | 4.44× | 3.01× |
| bugfix-javascript-complex-numbers | pass, 0.6, 5, 4 / 0 / 0 | pass, 1.7, 6, 5 / 0 / 0 | runaway (turns), 11.8, 41, 40 / 0 / 0 | pass, 1.5, 7, 6 / 0 / 0 | 0.37× | 0.05× | 0.41× |
| bugfix-python-pig-latin | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.6, 6, 6 / 1 / 0 | pass, 1.7, 6, 6 / 1 / 0 | pass, 1.4, 5, 5 / 1 / 0 | 0.83× | 0.78× | 0.92× |
| bugfix-javascript-variable-length-quantity | pass, 2.8, 5, 5 / 0 / 0 | pass, 8.3, 5, 5 / 0 / 0 | pass, 4.6, 6, 6 / 0 / 0 | pass, 11.0, 6, 6 / 0 / 0 | 0.34× | 0.61× | 0.25× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 22.9 | 1.0 | 2.47, 8.30 | 148 | 28.5 | 61 / 0 / 0 | 0 | 35120 (2927) | 0 (0; 0.0 of 237.8) | 19.67 (bugfix-python-affine-cipher, 1) | 473.3 (39439) | 15.02 | 334.4 / 388.6 / 307.0 |
| c05 | 12 / 12 | 23.1 | 1.4 | 3.18, 8.39 | 156 | 29.0 | 57 / 1 / 0 | 0 | 39317 (3276) | 0 (0; 0.0 of 252.8) | 19.90 (bugfix-python-affine-cipher, 1) | 480.6 (40050) | 14.97 | 334.8 / 393.5 / 307.5 |
| pre2 | 11 / 12 | 31.6 | 1.6 | 2.38, 8.42 | 148 | 28.1 | 101 / 2 / 0 | 1 | 57701 (4808) | 0 (0; 0.0 of 388.6) | 19.75 (bugfix-python-affine-cipher, 1) | 658.9 (54909) | 15.96 | 334.2 / 391.7 / 307.6 |
| c052 | 12 / 12 | 29.3 | 1.4 | 2.82, 8.38 | 153 | 28.3 | 64 / 1 / 0 | 0 | 40693 (3391) | 0 (0; 0.0 of 266.2) | 19.80 (bugfix-python-affine-cipher, 1) | 600.3 (50026) | 14.52 | 331.7 / 389.8 / 304.6 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- c05 against pre: 23.1 against 22.9 minutes in all (0.99× faster), per task 0.91× (geometric mean, range 0.34–3.92); passed 12 against 12
- pre2 against pre: 31.6 against 22.9 minutes in all (0.72× faster), per task 0.72× (geometric mean, range 0.05–4.44); passed 11 against 12
- c052 against pre: 29.3 against 22.9 minutes in all (0.78× faster), per task 0.82× (geometric mean, range 0.25–3.01); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 66 requests (0 same size, 0 changed)
- c05: graph reallocations 0 of 63 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 105 requests (0 same size, 0 changed)
- c052: graph reallocations 0 of 70 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | c05: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | c052: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 4.93, 789 | 12, 4.97, 789 | 12, 5.13, 809 | 12, 5.03, 789 |
| 2 | 12, 8.26, 1574 | 12, 8.29, 1574 | 12, 8.42, 1648 | 12, 8.20, 1458 |
| 3 | 12, 2.47, 312 | 12, 2.82, 308 | 12, 2.85, 334 | 12, 2.96, 334 |
| 4 | 12, 1.07, 30 | 12, 1.08, 31 | 12, 1.07, 30 | 12, 1.07, 31 |
| 5 | 12, 1.69, 76 | 12, 1.59, 74 | 12, 1.83, 112 | 12, 1.78, 102 |
| 6 | 3, 1.66, 96 | 3, 3.26, 383 | 5, 1.71, 104 | 6, 1.26, 40 |
| 7 | 3, 3.80, 361 | 0, —, — | 3, 1.92, 174 | 2, 1.56, 95 |
| 8 | 0, —, — | 0, —, — | 2, 1.49, 55 | 1, 1.58, 64 |
| 9 | 0, —, — | 0, —, — | 2, 5.73, 896 | 1, 3.96, 344 |
| 10 | 0, —, — | 0, —, — | 2, 4.56, 670 | 0, —, — |
| 11 | 0, —, — | 0, —, — | 2, 2.60, 187 | 0, —, — |
| 12 | 0, —, — | 0, —, — | 1, 0.85, 19 | 0, —, — |
| 13 | 0, —, — | 0, —, — | 1, 1.36, 50 | 0, —, — |
| 14 | 0, —, — | 0, —, — | 1, 4.78, 693 | 0, —, — |
| 15 | 0, —, — | 0, —, — | 1, 5.05, 751 | 0, —, — |
| 16 | 0, —, — | 0, —, — | 1, 12.13, 2016 | 0, —, — |
| 17 | 0, —, — | 0, —, — | 1, 7.10, 1109 | 0, —, — |
| 18 | 0, —, — | 0, —, — | 1, 1.26, 41 | 0, —, — |
| 19 | 0, —, — | 0, —, — | 1, 1.86, 99 | 0, —, — |
| 20 | 0, —, — | 0, —, — | 1, 3.89, 520 | 0, —, — |
| 21 | 0, —, — | 0, —, — | 1, 2.39, 259 | 0, —, — |
| 22 | 0, —, — | 0, —, — | 1, 2.21, 190 | 0, —, — |
| 23 | 0, —, — | 0, —, — | 1, 2.19, 192 | 0, —, — |
| 24 | 0, —, — | 0, —, — | 1, 1.76, 79 | 0, —, — |
| 25 | 0, —, — | 0, —, — | 1, 2.37, 256 | 0, —, — |
| 26 | 0, —, — | 0, —, — | 1, 5.54, 807 | 0, —, — |
| 27 | 0, —, — | 0, —, — | 1, 2.38, 234 | 0, —, — |
| 28 | 0, —, — | 0, —, — | 1, 0.93, 19 | 0, —, — |
| 29 | 0, —, — | 0, —, — | 1, 0.90, 19 | 0, —, — |
| 30 | 0, —, — | 0, —, — | 1, 8.19, 1301 | 0, —, — |
| 31 | 0, —, — | 0, —, — | 1, 0.95, 19 | 0, —, — |
| 32 | 0, —, — | 0, —, — | 1, 1.42, 46 | 0, —, — |
| 33 | 0, —, — | 0, —, — | 1, 2.50, 291 | 0, —, — |
| 34 | 0, —, — | 0, —, — | 1, 1.24, 29 | 0, —, — |
| 35 | 0, —, — | 0, —, — | 1, 7.32, 1153 | 0, —, — |
| 36 | 0, —, — | 0, —, — | 1, 3.78, 436 | 0, —, — |
| 37 | 0, —, — | 0, —, — | 1, 3.98, 520 | 0, —, — |
| 38 | 0, —, — | 0, —, — | 1, 1.22, 32 | 0, —, — |
| 39 | 0, —, — | 0, —, — | 1, 4.25, 581 | 0, —, — |
| 40 | 0, —, — | 0, —, — | 1, 2.27, 180 | 0, —, — |
| 41 | 0, —, — | 0, —, — | 1, —, — | 0, —, — |
