48 scored attempts, arms pre, fast, pre2, fast2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | fast: result, min, turns, tool calls | pre2: result, min, turns, tool calls | fast2: result, min, turns, tool calls | time pre / fast | time pre / pre2 | time pre / fast2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.2, 8, 8 / 1 / 0 | pass, 2.3, 7, 7 / 0 / 0 | pass, 2.5, 5, 5 / 0 / 0 | pass, 2.2, 6, 6 / 1 / 0 | 0.96× | 0.89× | 1.00× |
| bugfix-javascript-space-age | pass, 0.9, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.0, 6, 5 / 0 / 0 | 1.33× | 1.27× | 0.90× |
| bugfix-python-phone-number | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 1.02× | 0.86× | 0.97× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 0.94× | 1.09× | 0.89× |
| bugfix-python-variable-length-quantity | pass, 2.6, 5, 5 / 0 / 0 | pass, 1.7, 7, 6 / 0 / 0 | pass, 3.0, 8, 8 / 1 / 0 | pass, 1.3, 5, 5 / 0 / 0 | 1.50× | 0.85× | 1.89× |
| bugfix-javascript-phone-number | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | 0.94× | 1.14× | 0.88× |
| bugfix-python-list-ops | pass, 1.6, 5, 5 / 0 / 0 | pass, 2.9, 6, 5 / 0 / 0 | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | 0.54× | 1.18× | 0.86× |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.0, 9, 8 / 0 / 0 | pass, 0.7, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.69× | 0.93× | 0.94× |
| bugfix-python-scale-generator | pass, 2.0, 7, 7 / 0 / 0 | pass, 4.8, 8, 8 / 0 / 0 | pass, 2.4, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | 0.42× | 0.84× | 1.13× |
| bugfix-javascript-complex-numbers | pass, 0.6, 5, 4 / 0 / 0 | pass, 1.2, 7, 6 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.0, 6, 6 / 1 / 0 | 0.50× | 0.61× | 0.59× |
| bugfix-python-pig-latin | pass, 1.7, 5, 4 / 1 / 0 | pass, 3.1, 9, 8 / 1 / 0 | pass, 1.5, 6, 5 / 1 / 0 | pass, 1.9, 6, 6 / 0 / 0 | 0.55× | 1.16× | 0.89× |
| bugfix-javascript-variable-length-quantity | pass, 1.4, 5, 5 / 0 / 0 | pass, 9.7, 5, 6 / 0 / 0 | pass, 1.7, 6, 6 / 0 / 0 | pass, 3.3, 5, 5 / 0 / 0 | 0.15× | 0.86× | 0.43× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 16.0 | 1.2 | 2.45, 8.07 | 156 | 28.1 | 59 / 2 / 0 | 0 | 37037 (3086) | 0 (0; 0.0 of 236.8) | 19.50 (bugfix-python-affine-cipher, 1) | 336.6 (28046) | 17.27 | 335.1 / 390.6 / 308.7 |
| fast | 12 / 12 | 29.7 | 1.4 | 2.36, 7.77 | 147 | 28.8 | 71 / 1 / 0 | 0 | 38436 (3203) | 0 (0; 0.0 of 261.6) | 19.63 (bugfix-python-affine-cipher, 1) | 614.5 (51206) | 14.29 | 335.0 / 390.9 / 308.7 |
| pre2 | 12 / 12 | 17.1 | 1.2 | 2.72, 8.04 | 159 | 28.2 | 59 / 2 / 0 | 0 | 38812 (3234) | 0 (0; 0.0 of 244.2) | 19.33 (bugfix-python-affine-cipher, 1) | 360.2 (30018) | 16.92 | 335.0 / 393.5 / 308.5 |
| fast2 | 12 / 12 | 17.7 | 1.2 | 2.36, 8.39 | 163 | 29.0 | 61 / 2 / 0 | 0 | 38992 (3249) | 0 (0; 0.0 of 239.4) | 19.52 (bugfix-python-affine-cipher, 1) | 372.5 (31043) | 16.15 | 335.5 / 395.4 / 307.9 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- fast against pre: 29.7 against 16.0 minutes in all (0.54× faster), per task 0.69× (geometric mean, range 0.15–1.50); passed 12 against 12
- pre2 against pre: 17.1 against 16.0 minutes in all (0.93× faster), per task 0.95× (geometric mean, range 0.61–1.27); passed 12 against 12
- fast2 against pre: 17.7 against 16.0 minutes in all (0.90× faster), per task 0.90× (geometric mean, range 0.43–1.89); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 65 requests (0 same size, 0 changed)
- fast: graph reallocations 0 of 78 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- fast2: graph reallocations 0 of 64 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | fast: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | fast2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.00, 789 | 12, 4.87, 789 | 12, 4.90, 789 | 12, 4.82, 789 |
| 2 | 12, 8.01, 1648 | 12, 6.98, 1187 | 12, 8.04, 1574 | 12, 8.23, 1726 |
| 3 | 12, 2.78, 328 | 12, 3.35, 428 | 12, 2.84, 356 | 12, 2.43, 308 |
| 4 | 12, 1.06, 31 | 12, 1.11, 31 | 12, 1.07, 32 | 12, 1.06, 30 |
| 5 | 12, 1.75, 107 | 12, 1.18, 37 | 11, 1.73, 96 | 12, 1.11, 36 |
| 6 | 2, 1.13, 31 | 7, 1.35, 44 | 3, 1.63, 117 | 4, 1.76, 98 |
| 7 | 2, 2.60, 282 | 6, 1.86, 131 | 1, 1.81, 159 | 0, —, — |
| 8 | 1, 1.12, 30 | 3, 1.81, 117 | 1, 1.42, 46 | 0, —, — |
| 9 | 0, —, — | 2, 1.92, 186 | 0, —, — | 0, —, — |
