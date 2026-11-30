48 scored attempts, arms pre, mbd, pre2, mbd2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | mbd: result, min, turns, tool calls | pre2: result, min, turns, tool calls | mbd2: result, min, turns, tool calls | time pre / mbd | time pre / pre2 | time pre / mbd2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.7, 7, 7 / 0 / 0 | pass, 2.1, 7, 7 / 0 / 0 | pass, 2.7, 5, 5 / 0 / 0 | pass, 2.1, 5, 5 / 0 / 0 | 1.33× | 1.01× | 1.33× |
| bugfix-javascript-space-age | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.4, 7, 6 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.48× | 0.90× | 0.99× |
| bugfix-python-phone-number | pass, 1.0, 6, 6 / 0 / 0 | pass, 1.3, 7, 7 / 1 / 0 | pass, 1.2, 6, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 0.75× | 0.85× | 1.06× |
| bugfix-javascript-triangle | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.04× | 1.06× | 1.12× |
| bugfix-python-variable-length-quantity | pass, 1.1, 5, 5 / 0 / 0 | pass, 3.7, 5, 5 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 0.29× | 0.57× | 1.17× |
| bugfix-javascript-phone-number | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.91× | 1.04× | 1.28× |
| bugfix-python-list-ops | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | 0.85× | 1.19× | 1.29× |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 1.01× | 1.06× | 0.92× |
| bugfix-python-scale-generator | pass, 11.4, 5, 5 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | pass, 3.0, 5, 5 / 0 / 0 | 6.02× | 5.96× | 3.78× |
| bugfix-javascript-complex-numbers | runaway (time), 12.0, 34, 33 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 13.34× | 17.05× | 17.67× |
| bugfix-python-pig-latin | pass, 1.4, 6, 5 / 0 / 0 | pass, 1.4, 5, 4 / 0 / 0 | pass, 2.5, 6, 6 / 0 / 0 | pass, 2.1, 7, 7 / 1 / 0 | 0.97× | 0.57× | 0.66× |
| bugfix-javascript-variable-length-quantity | pass, 1.4, 5, 5 / 0 / 0 | pass, 2.6, 7, 8 / 2 / 0 | pass, 1.9, 7, 7 / 1 / 0 | pass, 1.5, 5, 5 / 0 / 0 | 0.53× | 0.74× | 0.93× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 11 / 12 | 35.4 | 1.2 | 2.36, 8.72 | 151 | 27.3 | 87 / 0 / 0 | 1 | 54338 (4528) | 0 (0; 0.0 of 360.7) | 20.20 (bugfix-python-affine-cipher, 1) | 728.8 (60734) | 15.80 | 332.4 / 390.7 / 299.3 |
| mbd | 12 / 12 | 19.4 | 1.4 | 2.46, 8.92 | 157 | 29.3 | 65 / 3 / 0 | 0 | 39994 (3333) | 0 (0; 0.0 of 255.5) | 19.55 (bugfix-python-affine-cipher, 1) | 407.1 (33924) | 15.76 | 335.3 / 392.9 / 307.4 |
| pre2 | 12 / 12 | 16.9 | 1.2 | 3.21, 8.31 | 150 | 29.1 | 59 / 1 / 0 | 0 | 36366 (3030) | 0 (0; 0.0 of 243.2) | 19.84 (bugfix-python-affine-cipher, 1) | 355.1 (29588) | 16.48 | 336.0 / 390.8 / 308.5 |
| mbd2 | 12 / 12 | 15.1 | 0.9 | 2.80, 8.34 | 152 | 28.8 | 57 / 1 / 0 | 0 | 35235 (2936) | 0 (0; 0.0 of 232.0) | 19.46 (bugfix-python-affine-cipher, 1) | 319.7 (26639) | 17.20 | 336.4 / 392.2 / 309.2 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- mbd against pre: 19.4 against 35.4 minutes in all (1.83× faster), per task 1.14× (geometric mean, range 0.29–13.34); passed 12 against 11
- pre2 against pre: 16.9 against 35.4 minutes in all (2.10× faster), per task 1.31× (geometric mean, range 0.57–17.05); passed 12 against 11
- mbd2 against pre: 15.1 against 35.4 minutes in all (2.34× faster), per task 1.49× (geometric mean, range 0.66–17.67); passed 12 against 11

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 92 requests (0 same size, 0 changed)
- mbd: graph reallocations 0 of 68 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 65 requests (0 same size, 0 changed)
- mbd2: graph reallocations 0 of 62 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | mbd: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | mbd2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.28, 809 | 12, 4.92, 789 | 12, 4.98, 789 | 12, 4.95, 789 |
| 2 | 12, 8.32, 1648 | 12, 8.27, 1648 | 12, 8.28, 1574 | 12, 8.34, 1574 |
| 3 | 12, 3.17, 348 | 12, 2.47, 313 | 12, 3.23, 355 | 12, 2.87, 352 |
| 4 | 12, 1.08, 31 | 12, 1.09, 32 | 12, 1.07, 31 | 12, 1.06, 31 |
| 5 | 12, 1.68, 87 | 12, 1.73, 96 | 12, 1.64, 72 | 12, 1.79, 102 |
| 6 | 4, 2.00, 174 | 4, 1.97, 152 | 4, 1.88, 124 | 1, 1.10, 32 |
| 7 | 2, 1.25, 42 | 4, 1.98, 144 | 1, 1.85, 118 | 1, 1.68, 100 |
| 8 | 1, 1.21, 39 | 0, —, — | 0, —, — | 0, —, — |
| 9 | 1, 11.14, 2089 | 0, —, — | 0, —, — | 0, —, — |
| 10 | 1, 2.28, 254 | 0, —, — | 0, —, — | 0, —, — |
| 11 | 1, 3.19, 343 | 0, —, — | 0, —, — | 0, —, — |
| 12 | 1, 0.90, 19 | 0, —, — | 0, —, — | 0, —, — |
| 13 | 1, 4.98, 717 | 0, —, — | 0, —, — | 0, —, — |
| 14 | 1, 1.01, 26 | 0, —, — | 0, —, — | 0, —, — |
| 15 | 1, 3.81, 548 | 0, —, — | 0, —, — | 0, —, — |
| 16 | 1, 7.07, 1149 | 0, —, — | 0, —, — | 0, —, — |
| 17 | 1, 1.51, 59 | 0, —, — | 0, —, — | 0, —, — |
| 18 | 1, 2.00, 169 | 0, —, — | 0, —, — | 0, —, — |
| 19 | 1, 2.21, 222 | 0, —, — | 0, —, — | 0, —, — |
| 20 | 1, 0.99, 19 | 0, —, — | 0, —, — | 0, —, — |
| 21 | 1, 2.26, 254 | 0, —, — | 0, —, — | 0, —, — |
| 22 | 1, 2.30, 254 | 0, —, — | 0, —, — | 0, —, — |
| 23 | 1, 16.99, 3073 | 0, —, — | 0, —, — | 0, —, — |
| 24 | 1, 3.84, 560 | 0, —, — | 0, —, — | 0, —, — |
| 25 | 1, 6.96, 1040 | 0, —, — | 0, —, — | 0, —, — |
| 26 | 1, 1.28, 29 | 0, —, — | 0, —, — | 0, —, — |
| 27 | 1, 3.47, 347 | 0, —, — | 0, —, — | 0, —, — |
| 28 | 1, 0.92, 19 | 0, —, — | 0, —, — | 0, —, — |
| 29 | 1, 2.35, 232 | 0, —, — | 0, —, — | 0, —, — |
| 30 | 1, 3.58, 430 | 0, —, — | 0, —, — | 0, —, — |
| 31 | 1, 2.02, 149 | 0, —, — | 0, —, — | 0, —, — |
| 32 | 1, 19.74, 2602 | 0, —, — | 0, —, — | 0, —, — |
| 33 | 1, 2.30, 221 | 0, —, — | 0, —, — | 0, —, — |
| 34 | 1, —, — | 0, —, — | 0, —, — | 0, —, — |
