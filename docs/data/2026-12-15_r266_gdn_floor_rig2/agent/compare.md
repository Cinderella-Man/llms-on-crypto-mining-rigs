48 scored attempts, arms pre, gdn, pre2, gdn2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | gdn: result, min, turns, tool calls | pre2: result, min, turns, tool calls | gdn2: result, min, turns, tool calls | time pre / gdn | time pre / pre2 | time pre / gdn2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 6.2, 6, 5 / 0 / 0 | pass, 2.6, 7, 7 / 1 / 0 | pass, 2.1, 7, 6 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | 2.38× | 2.99× | 3.24× |
| bugfix-javascript-space-age | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | 1.27× | 1.21× | 1.49× |
| bugfix-python-phone-number | pass, 1.0, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.3, 7, 6 / 0 / 0 | 1.17× | 1.00× | 0.82× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.6, 4, 3 / 0 / 0 | 1.07× | 0.96× | 1.18× |
| bugfix-python-variable-length-quantity | pass, 10.0, 8, 9 / 1 / 0 | fail (23/31), 2.0, 3, 3 / 0 / 0 | pass, 1.6, 5, 4 / 0 / 0 | pass, 3.5, 5, 5 / 0 / 0 | 4.93× | 6.19× | 2.84× |
| bugfix-javascript-phone-number | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.15× | 1.11× | 1.22× |
| bugfix-python-list-ops | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | 0.90× | 0.70× | 0.96× |
| bugfix-javascript-grade-school | pass, 0.8, 6, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.04× | 1.13× | 1.20× |
| bugfix-python-scale-generator | pass, 2.6, 5, 5 / 0 / 0 | pass, 3.0, 5, 5 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 2.1, 5, 5 / 0 / 0 | 0.88× | 1.67× | 1.22× |
| bugfix-javascript-complex-numbers | pass, 1.3, 7, 6 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | runaway (turns), 11.9, 41, 40 / 0 / 0 | 1.32× | 0.87× | 0.11× |
| bugfix-python-pig-latin | pass, 2.7, 5, 5 / 0 / 0 | pass, 1.5, 5, 4 / 0 / 0 | pass, 2.6, 9, 8 / 1 / 0 | pass, 2.0, 5, 5 / 0 / 0 | 1.74× | 1.02× | 1.31× |
| bugfix-javascript-variable-length-quantity | pass, 4.9, 6, 6 / 0 / 0 | pass, 3.6, 5, 5 / 0 / 0 | pass, 8.2, 6, 6 / 0 / 0 | pass, 10.5, 5, 6 / 0 / 0 | 1.36× | 0.59× | 0.46× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 32.9 | 1.2 | 2.86, 8.41 | 148 | 29.1 | 64 / 1 / 0 | 0 | 37509 (3126) | 0 (0; 0.0 of 254.1) | 19.96 (bugfix-python-affine-cipher, 1) | 677.6 (56465) | 13.76 | 334.7 / 390.9 / 308.5 |
| gdn | 11 / 12 | 18.6 | 1.1 | 2.83, 9.09 | 160 | 29.6 | 55 / 1 / 0 | 0 | 38319 (3193) | 0 (0; 0.0 of 238.9) | 19.59 (bugfix-python-affine-cipher, 1) | 385.6 (32137) | 15.33 | 331.9 / 389.5 / 304.5 |
| pre2 | 12 / 12 | 23.0 | 1.5 | 2.39, 9.15 | 157 | 29.4 | 59 / 1 / 0 | 0 | 39440 (3287) | 0 (0; 0.0 of 251.6) | 19.86 (bugfix-python-affine-cipher, 1) | 473.4 (39448) | 14.66 | 331.0 / 389.3 / 303.9 |
| gdn2 | 11 / 12 | 37.0 | 1.6 | 2.42, 8.43 | 149 | 28.6 | 92 / 0 / 0 | 1 | 53081 (4423) | 0 (0; 0.0 of 356.4) | 19.68 (bugfix-python-affine-cipher, 1) | 755.9 (62995) | 14.64 | 331.1 / 387.3 / 296.1 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- gdn against pre: 18.6 against 32.9 minutes in all (1.77× faster), per task 1.40× (geometric mean, range 0.88–4.93); passed 11 against 12
- pre2 against pre: 23.0 against 32.9 minutes in all (1.43× faster), per task 1.26× (geometric mean, range 0.59–6.19); passed 12 against 12
- gdn2 against pre: 37.0 against 32.9 minutes in all (0.89× faster), per task 1.03× (geometric mean, range 0.11–3.24); passed 11 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 68 requests (0 same size, 0 changed)
- gdn: graph reallocations 0 of 60 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 66 requests (0 same size, 0 changed)
- gdn2: graph reallocations 0 of 96 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | gdn: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | gdn2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.13, 789 | 12, 5.05, 789 | 12, 5.00, 789 | 12, 5.11, 809 |
| 2 | 12, 8.31, 1574 | 12, 8.64, 1725 | 12, 8.29, 1574 | 12, 8.28, 1573 |
| 3 | 12, 3.38, 348 | 12, 2.83, 332 | 12, 3.28, 348 | 12, 2.47, 318 |
| 4 | 12, 1.10, 31 | 11, 1.09, 31 | 12, 1.07, 31 | 12, 1.10, 31 |
| 5 | 12, 1.68, 82 | 11, 1.75, 91 | 11, 1.26, 44 | 11, 1.83, 120 |
| 6 | 5, 1.18, 33 | 1, 1.11, 32 | 3, 1.11, 32 | 2, 1.66, 164 |
| 7 | 2, 2.20, 198 | 1, 1.70, 67 | 2, 1.23, 41 | 2, 2.01, 169 |
| 8 | 1, 1.62, 57 | 0, —, — | 1, 1.04, 32 | 1, 2.32, 206 |
| 9 | 0, —, — | 0, —, — | 1, 2.40, 305 | 1, 1.35, 50 |
| 10 | 0, —, — | 0, —, — | 0, —, — | 1, 3.34, 454 |
| 11 | 0, —, — | 0, —, — | 0, —, — | 1, 9.20, 1499 |
| 12 | 0, —, — | 0, —, — | 0, —, — | 1, 4.13, 594 |
| 13 | 0, —, — | 0, —, — | 0, —, — | 1, 3.35, 458 |
| 14 | 0, —, — | 0, —, — | 0, —, — | 1, 1.78, 111 |
| 15 | 0, —, — | 0, —, — | 0, —, — | 1, 2.28, 292 |
| 16 | 0, —, — | 0, —, — | 0, —, — | 1, 7.35, 1112 |
| 17 | 0, —, — | 0, —, — | 0, —, — | 1, 3.34, 342 |
| 18 | 0, —, — | 0, —, — | 0, —, — | 1, 6.40, 1010 |
| 19 | 0, —, — | 0, —, — | 0, —, — | 1, 2.38, 275 |
| 20 | 0, —, — | 0, —, — | 0, —, — | 1, 1.34, 37 |
| 21 | 0, —, — | 0, —, — | 0, —, — | 1, 0.90, 19 |
| 22 | 0, —, — | 0, —, — | 0, —, — | 1, 5.66, 932 |
| 23 | 0, —, — | 0, —, — | 0, —, — | 1, 11.57, 1766 |
| 24 | 0, —, — | 0, —, — | 0, —, — | 1, 5.58, 865 |
| 25 | 0, —, — | 0, —, — | 0, —, — | 1, 1.88, 147 |
| 26 | 0, —, — | 0, —, — | 0, —, — | 1, 4.10, 557 |
| 27 | 0, —, — | 0, —, — | 0, —, — | 1, 2.21, 208 |
| 28 | 0, —, — | 0, —, — | 0, —, — | 1, 2.37, 232 |
| 29 | 0, —, — | 0, —, — | 0, —, — | 1, 2.27, 213 |
| 30 | 0, —, — | 0, —, — | 0, —, — | 1, 2.26, 225 |
| 31 | 0, —, — | 0, —, — | 0, —, — | 1, 1.32, 39 |
| 32 | 0, —, — | 0, —, — | 0, —, — | 1, 1.30, 31 |
| 33 | 0, —, — | 0, —, — | 0, —, — | 1, 1.53, 54 |
| 34 | 0, —, — | 0, —, — | 0, —, — | 1, 3.33, 349 |
| 35 | 0, —, — | 0, —, — | 0, —, — | 1, 1.29, 31 |
| 36 | 0, —, — | 0, —, — | 0, —, — | 1, 1.77, 98 |
| 37 | 0, —, — | 0, —, — | 0, —, — | 1, 2.37, 224 |
| 38 | 0, —, — | 0, —, — | 0, —, — | 1, 2.55, 280 |
| 39 | 0, —, — | 0, —, — | 0, —, — | 1, 5.03, 684 |
| 40 | 0, —, — | 0, —, — | 0, —, — | 1, 2.06, 164 |
| 41 | 0, —, — | 0, —, — | 0, —, — | 1, —, — |
