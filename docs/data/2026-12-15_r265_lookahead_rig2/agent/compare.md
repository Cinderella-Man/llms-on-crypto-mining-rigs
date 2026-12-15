48 scored attempts, arms pre, la5, pre2, la52; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | la5: result, min, turns, tool calls | pre2: result, min, turns, tool calls | la52: result, min, turns, tool calls | time pre / la5 | time pre / pre2 | time pre / la52 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.0, 8, 8 / 1 / 0 | pass, 2.8, 9, 9 / 1 / 0 | pass, 1.6, 7, 7 / 1 / 0 | pass, 3.3, 8, 8 / 1 / 0 | 0.72× | 1.25× | 0.61× |
| bugfix-javascript-space-age | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.3, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.98× | 0.50× | 0.92× |
| bugfix-python-phone-number | pass, 0.8, 5, 5 / 0 / 0 | pass, 1.0, 6, 6 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.76× | 0.81× | 1.04× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 4, 3 / 0 / 0 | 1.10× | 0.95× | 1.16× |
| bugfix-python-variable-length-quantity | pass, 1.3, 5, 5 / 0 / 0 | pass, 3.6, 6, 6 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.5, 6, 6 / 0 / 0 | 0.37× | 0.88× | 0.87× |
| bugfix-javascript-phone-number | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.0, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 0.69× | 0.85× | 0.86× |
| bugfix-python-list-ops | pass, 2.0, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | 1.32× | 1.40× | 1.87× |
| bugfix-javascript-grade-school | pass, 0.8, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.9, 4, 3 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | 1.11× | 0.89× | 1.23× |
| bugfix-python-scale-generator | runaway (time), 12.0, 2, 2 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 3.4, 6, 6 / 0 / 0 | 6.92× | 8.65× | 3.56× |
| bugfix-javascript-complex-numbers | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | 1.08× | 1.60× | 1.09× |
| bugfix-python-pig-latin | pass, 1.7, 5, 5 / 0 / 0 | pass, 2.2, 6, 6 / 0 / 0 | pass, 1.9, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | 0.79× | 0.92× | 1.13× |
| bugfix-javascript-variable-length-quantity | pass, 5.0, 5, 5 / 0 / 0 | pass, 2.4, 6, 6 / 0 / 0 | pass, 2.0, 5, 5 / 0 / 0 | pass, 2.2, 5, 5 / 0 / 0 | 2.10× | 2.54× | 2.31× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 11 / 12 | 28.5 | 1.1 | 3.26, 9.01 | 157 | 29.4 | 55 / 1 / 0 | 1 | 37058 (3088) | 0 (0; 0.0 of 235.9) | 19.78 (bugfix-python-affine-cipher, 1) | 593.9 (49492) | 27.27 | 337.4 / 396.1 / 310.0 |
| la5 | 12 / 12 | 19.0 | 1.3 | 2.38, 8.55 | 150 | 29.5 | 64 / 1 / 0 | 0 | 38434 (3203) | 0 (0; 0.0 of 257.1) | 19.96 (bugfix-python-affine-cipher, 1) | 408.9 (34074) | 16.15 | 345.5 / 393.3 / 311.7 |
| pre2 | 12 / 12 | 15.0 | 1.3 | 3.24, 8.37 | 151 | 28.9 | 56 / 1 / 0 | 0 | 36596 (3050) | 0 (0; 0.0 of 242.4) | 20.08 (bugfix-python-affine-cipher, 1) | 321.0 (26751) | 17.75 | 339.6 / 395.4 / 312.3 |
| la52 | 12 / 12 | 17.3 | 0.9 | 2.40, 8.84 | 154 | 28.5 | 59 / 1 / 0 | 0 | 37895 (3158) | 0 (0; 0.0 of 245.4) | 20.16 (bugfix-python-affine-cipher, 1) | 374.4 (31198) | 17.27 | 348.0 / 397.1 / 314.4 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- la5 against pre: 19.0 against 28.5 minutes in all (1.50× faster), per task 1.09× (geometric mean, range 0.37–6.92); passed 12 against 11
- pre2 against pre: 15.0 against 28.5 minutes in all (1.90× faster), per task 1.25× (geometric mean, range 0.50–8.65); passed 12 against 11
- la52 against pre: 17.3 against 28.5 minutes in all (1.65× faster), per task 1.23× (geometric mean, range 0.61–3.56); passed 12 against 11

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 58 requests (0 same size, 0 changed)
- la5: graph reallocations 0 of 68 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 61 requests (0 same size, 0 changed)
- la52: graph reallocations 0 of 64 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | la5: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | la52: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.01, 789 | 12, 5.24, 789 | 12, 5.18, 789 | 12, 5.01, 789 |
| 2 | 12, 8.36, 1705 | 12, 8.49, 1648 | 12, 8.27, 1574 | 12, 8.71, 1668 |
| 3 | 11, 3.26, 336 | 12, 2.83, 320 | 12, 3.24, 350 | 12, 2.83, 320 |
| 4 | 11, 1.07, 31 | 12, 1.07, 31 | 12, 1.07, 31 | 12, 1.07, 32 |
| 5 | 10, 1.81, 108 | 12, 1.70, 90 | 11, 1.79, 109 | 11, 1.68, 91 |
| 6 | 1, 1.89, 129 | 5, 1.98, 155 | 1, 1.03, 27 | 3, 2.19, 244 |
| 7 | 1, 1.08, 32 | 1, 1.09, 32 | 1, 3.36, 377 | 1, 1.10, 32 |
| 8 | 1, 1.81, 109 | 1, 1.83, 73 | 0, —, — | 1, 1.82, 70 |
| 9 | 0, —, — | 1, 3.64, 349 | 0, —, — | 0, —, — |
