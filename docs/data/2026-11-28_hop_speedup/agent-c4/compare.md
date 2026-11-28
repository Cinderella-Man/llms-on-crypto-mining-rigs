48 scored attempts, arms pre, c4, pre2, c42; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | c4: result, min, turns, tool calls | pre2: result, min, turns, tool calls | c42: result, min, turns, tool calls | time pre / c4 | time pre / pre2 | time pre / c42 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.3, 6, 6 / 0 / 0 | pass, 3.7, 5, 5 / 0 / 0 | pass, 2.5, 7, 7 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | 0.62× | 0.90× | 1.44× |
| bugfix-javascript-space-age | pass, 0.8, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.4, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 1.21× | 0.56× | 0.95× |
| bugfix-python-phone-number | pass, 1.5, 6, 6 / 0 / 0 | pass, 1.4, 7, 7 / 0 / 0 | pass, 0.9, 6, 5 / 0 / 0 | pass, 1.3, 8, 7 / 1 / 0 | 1.11× | 1.62× | 1.12× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.9, 6, 5 / 0 / 0 | 0.90× | 0.88× | 0.75× |
| bugfix-python-variable-length-quantity | pass, 1.5, 6, 6 / 0 / 0 | pass, 2.7, 5, 5 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 4.6, 5, 6 / 0 / 0 | 0.55× | 1.45× | 0.32× |
| bugfix-javascript-phone-number | pass, 1.3, 6, 6 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.53× | 1.92× | 1.79× |
| bugfix-python-list-ops | pass, 2.2, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | 1.46× | 1.38× | 1.83× |
| bugfix-javascript-grade-school | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.88× | 0.87× | 0.97× |
| bugfix-python-scale-generator | pass, 1.7, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | pass, 3.8, 5, 5 / 0 / 0 | pass, 4.8, 5, 5 / 0 / 0 | 0.96× | 0.44× | 0.35× |
| bugfix-javascript-complex-numbers | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.3, 9, 8 / 1 / 0 | pass, 1.2, 6, 5 / 0 / 0 | pass, 2.0, 6, 5 / 0 / 0 | 0.77× | 0.81× | 0.50× |
| bugfix-python-pig-latin | pass, 2.2, 6, 6 / 0 / 0 | pass, 1.7, 6, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.4, 5, 4 / 0 / 0 | 1.28× | 1.44× | 1.53× |
| bugfix-javascript-variable-length-quantity | pass, 1.6, 6, 6 / 0 / 0 | pass, 5.2, 6, 6 / 0 / 0 | pass, 3.9, 5, 5 / 0 / 0 | pass, 3.8, 6, 6 / 0 / 0 | 0.32× | 0.42× | 0.43× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 17.3 | 1.5 | 2.37, 8.85 | 160 | 28.7 | 62 / 0 / 0 | 0 | 40086 (3340) | 0 (0; 0.0 of 250.8) | 19.70 (bugfix-python-affine-cipher, 1) | 359.9 (29991) | 16.63 | 331.0 / 391.1 / 305.6 |
| c4 | 12 / 12 | 22.1 | 1.4 | 3.14, 8.91 | 157 | 29.4 | 63 / 1 / 0 | 0 | 41071 (3423) | 0 (0; 0.0 of 262.3) | 19.69 (bugfix-python-affine-cipher, 1) | 456.0 (38000) | 15.04 | 331.1 / 389.2 / 304.6 |
| pre2 | 12 / 12 | 20.0 | 1.3 | 3.27, 8.40 | 158 | 28.8 | 58 / 0 / 0 | 0 | 39961 (3330) | 0 (0; 0.0 of 253.3) | 19.62 (bugfix-python-affine-cipher, 1) | 414.0 (34497) | 15.72 | 330.9 / 389.4 / 303.5 |
| c42 | 12 / 12 | 23.8 | 1.4 | 3.18, 8.35 | 156 | 29.3 | 60 / 1 / 0 | 0 | 41085 (3424) | 0 (0; 0.0 of 262.6) | 19.48 (bugfix-python-affine-cipher, 1) | 489.8 (40815) | 14.71 | 330.0 / 388.8 / 303.6 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- c4 against pre: 22.1 against 17.3 minutes in all (0.78× faster), per task 0.89× (geometric mean, range 0.32–1.53); passed 12 against 12
- pre2 against pre: 20.0 against 17.3 minutes in all (0.87× faster), per task 0.95× (geometric mean, range 0.42–1.92); passed 12 against 12
- c42 against pre: 23.8 against 17.3 minutes in all (0.73× faster), per task 0.85× (geometric mean, range 0.32–1.83); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 65 requests (0 same size, 0 changed)
- c4: graph reallocations 0 of 68 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- c42: graph reallocations 0 of 66 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | c4: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | c42: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 4.98, 789 | 12, 4.90, 789 | 12, 4.96, 789 | 12, 4.95, 789 |
| 2 | 12, 8.54, 1727 | 12, 8.26, 1648 | 12, 8.20, 1574 | 12, 8.21, 1574 |
| 3 | 12, 2.78, 318 | 12, 2.85, 334 | 12, 2.86, 334 | 12, 2.87, 334 |
| 4 | 12, 1.08, 31 | 12, 1.08, 31 | 12, 1.11, 31 | 12, 1.10, 31 |
| 5 | 11, 1.71, 87 | 12, 1.77, 104 | 12, 1.70, 98 | 12, 1.72, 106 |
| 6 | 6, 1.85, 129 | 4, 3.15, 386 | 3, 1.11, 35 | 4, 1.86, 110 |
| 7 | 0, —, — | 2, 2.52, 260 | 1, 3.65, 414 | 1, 3.30, 352 |
| 8 | 0, —, — | 1, 1.05, 29 | 0, —, — | 1, 1.91, 158 |
| 9 | 0, —, — | 1, 1.71, 87 | 0, —, — | 0, —, — |
