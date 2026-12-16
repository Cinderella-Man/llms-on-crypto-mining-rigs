48 scored attempts, arms ref, new, ref2, new2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | ref: result, min, turns, tool calls | new: result, min, turns, tool calls | ref2: result, min, turns, tool calls | new2: result, min, turns, tool calls | time ref / new | time ref / ref2 | time ref / new2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.3, 11, 11 / 2 / 0 | pass, 2.3, 9, 9 / 2 / 0 | pass, 2.5, 9, 9 / 1 / 0 | pass, 3.3, 11, 11 / 2 / 0 | 1.04× | 0.95× | 0.71× |
| bugfix-javascript-space-age | pass, 0.9, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | pass, 0.9, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | 0.83× | 0.99× | 0.89× |
| bugfix-python-phone-number | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 2.5, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | 0.86× | 0.53× | 0.72× |
| bugfix-javascript-triangle | pass, 1.0, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | 1.03× | 1.01× | 1.02× |
| bugfix-python-variable-length-quantity | pass, 2.2, 6, 6 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | 1.46× | 1.13× | 1.27× |
| bugfix-javascript-phone-number | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.2, 4, 4 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 1.1, 4, 4 / 0 / 0 | 1.14× | 0.98× | 1.26× |
| bugfix-python-list-ops | pass, 2.6, 4, 4 / 0 / 0 | pass, 3.0, 5, 5 / 0 / 0 | pass, 1.5, 4, 4 / 0 / 0 | pass, 2.5, 5, 5 / 0 / 0 | 0.86× | 1.78× | 1.05× |
| bugfix-javascript-grade-school | pass, 1.0, 4, 4 / 0 / 0 | pass, 0.9, 4, 4 / 0 / 0 | pass, 0.9, 4, 4 / 0 / 0 | pass, 0.9, 4, 4 / 0 / 0 | 1.10× | 1.11× | 1.05× |
| bugfix-python-scale-generator | pass, 6.6, 9, 9 / 0 / 0 | pass, 6.6, 5, 5 / 0 / 0 | pass, 5.5, 7, 7 / 0 / 0 | pass, 3.6, 9, 9 / 1 / 0 | 1.00× | 1.21× | 1.81× |
| bugfix-javascript-complex-numbers | pass, 1.0, 4, 4 / 0 / 0 | pass, 1.0, 4, 4 / 0 / 0 | pass, 1.1, 4, 4 / 0 / 0 | pass, 1.1, 4, 4 / 0 / 0 | 0.98× | 0.95× | 0.95× |
| bugfix-python-pig-latin | pass, 3.0, 5, 5 / 0 / 0 | pass, 4.0, 9, 9 / 0 / 0 | pass, 2.8, 5, 5 / 0 / 0 | pass, 3.7, 7, 7 / 0 / 0 | 0.75× | 1.06× | 0.82× |
| bugfix-javascript-variable-length-quantity | pass, 1.5, 5, 5 / 0 / 0 | pass, 8.5, 12, 12 / 0 / 0 | pass, 3.8, 6, 6 / 0 / 0 | pass, 2.0, 5, 5 / 0 / 0 | 0.18× | 0.40× | 0.78× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 / 12 | 24.7 | 1.4 | 5.73, 10.17 | 98 | 18.5 | 66 / 2 / 0 | 0 | 36463 (3039) | 0 (0; 0.0 of 372.2) | 27.72 (bugfix-python-affine-cipher, 1) | 520.7 (43389) | 25.97 | 350.9 / 346.8 / 309.8 |
| new | 12 / 12 | 32.5 | 1.5 | 5.17, 10.38 | 94 | 18.9 | 70 / 2 / 0 | 0 | 36275 (3023) | 0 (0; 0.0 of 387.1) | 27.87 (bugfix-python-affine-cipher, 1) | 686.2 (57179) | 23.68 | 352.5 / 346.2 / 310.5 |
| ref2 | 12 / 12 | 25.6 | 1.7 | 6.38, 10.18 | 98 | 18.5 | 62 / 1 / 0 | 0 | 36012 (3001) | 0 (0; 0.0 of 366.3) | 27.78 (bugfix-python-affine-cipher, 1) | 540.3 (45029) | 25.57 | 352.2 / 345.8 / 309.7 |
| new2 | 12 / 12 | 23.6 | 1.8 | 5.24, 10.71 | 96 | 19.2 | 67 / 3 / 0 | 0 | 36270 (3022) | 0 (0; 0.0 of 377.6) | 28.02 (bugfix-python-affine-cipher, 1) | 498.2 (41516) | 25.88 | 352.0 / 345.0 / 307.8 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- new against ref: 32.5 against 24.7 minutes in all (0.76× faster), per task 0.86× (geometric mean, range 0.18–1.46); passed 12 against 12
- ref2 against ref: 25.6 against 24.7 minutes in all (0.97× faster), per task 0.95× (geometric mean, range 0.40–1.78); passed 12 against 12
- new2 against ref: 23.6 against 24.7 minutes in all (1.05× faster), per task 0.99× (geometric mean, range 0.71–1.81); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- ref: graph reallocations 0 of 66 requests (0 same size, 0 changed)
- new: graph reallocations 0 of 70 requests (0 same size, 0 changed)
- ref2: graph reallocations 0 of 62 requests (0 same size, 0 changed)
- new2: graph reallocations 0 of 67 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | ref: tasks, TTFT s, new prompt tokens | new: tasks, TTFT s, new prompt tokens | ref2: tasks, TTFT s, new prompt tokens | new2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 8.23, 789 | 12, 8.20, 789 | 12, 8.23, 789 | 12, 8.24, 789 |
| 2 | 12, 10.14, 1452 | 12, 10.35, 1452 | 12, 10.16, 1452 | 12, 10.44, 1452 |
| 3 | 12, 6.39, 316 | 12, 5.21, 262 | 12, 6.32, 316 | 12, 5.09, 228 |
| 4 | 12, 1.65, 40 | 12, 3.22, 124 | 12, 1.33, 32 | 12, 1.61, 40 |
| 5 | 7, 1.51, 36 | 7, 1.39, 36 | 7, 2.79, 104 | 7, 1.41, 36 |
| 6 | 3, 1.38, 36 | 3, 1.38, 33 | 3, 1.28, 28 | 3, 1.62, 40 |
| 7 | 2, 2.11, 68 | 3, 3.01, 117 | 2, 2.03, 63 | 3, 2.42, 81 |
| 8 | 2, 1.91, 51 | 3, 1.36, 32 | 1, 2.98, 116 | 2, 1.45, 36 |
| 9 | 2, 1.23, 28 | 3, 2.85, 96 | 1, 1.35, 35 | 2, 1.64, 44 |
| 10 | 1, 1.86, 52 | 1, 0.93, 18 | 0, —, — | 1, 1.39, 32 |
| 11 | 1, 6.29, 331 | 1, 1.45, 33 | 0, —, — | 1, 1.39, 35 |
| 12 | 0, —, — | 1, 2.33, 70 | 0, —, — | 0, —, — |
