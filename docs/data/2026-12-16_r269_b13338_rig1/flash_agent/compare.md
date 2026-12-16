48 scored attempts, arms ref, new, ref2, new2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | ref: result, min, turns, tool calls | new: result, min, turns, tool calls | ref2: result, min, turns, tool calls | new2: result, min, turns, tool calls | time ref / new | time ref / ref2 | time ref / new2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 1.8, 6, 6 / 0 / 0 | pass, 2.8, 5, 4 / 0 / 0 | pass, 2.1, 6, 6 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | 0.64× | 0.86× | 1.01× |
| bugfix-javascript-space-age | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 4, 3 / 0 / 0 | pass, 1.0, 6, 5 / 0 / 0 | 0.89× | 0.98× | 0.63× |
| bugfix-python-phone-number | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.13× | 1.10× | 1.32× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.2, 8, 7 / 0 / 0 | 1.01× | 1.01× | 0.58× |
| bugfix-python-variable-length-quantity | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.4, 7, 6 / 0 / 0 | pass, 1.3, 5, 5 / 0 / 0 | pass, 5.9, 5, 5 / 0 / 0 | 1.11× | 1.20× | 0.26× |
| bugfix-javascript-phone-number | pass, 1.1, 6, 5 / 0 / 0 | pass, 1.0, 6, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.15× | 1.33× | 1.58× |
| bugfix-python-list-ops | pass, 4.0, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 2.5, 7, 7 / 0 / 0 | 3.45× | 2.37× | 1.63× |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.11× | 1.05× | 1.04× |
| bugfix-python-scale-generator | pass, 1.6, 5, 5 / 0 / 0 | pass, 7.1, 7, 7 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 3.6, 5, 5 / 0 / 0 | 0.22× | 1.02× | 0.44× |
| bugfix-javascript-complex-numbers | pass, 1.1, 5, 4 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | 1.13× | 1.39× | 1.43× |
| bugfix-python-pig-latin | pass, 4.0, 11, 10 / 1 / 0 | pass, 3.7, 11, 11 / 2 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 2.1, 5, 5 / 0 / 0 | 1.07× | 2.69× | 1.85× |
| bugfix-javascript-variable-length-quantity | pass, 2.3, 6, 7 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 3.0, 10, 10 / 0 / 0 | pass, 3.6, 6, 6 / 0 / 0 | 1.68× | 0.76× | 0.63× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 / 12 | 20.4 | 1.3 | 2.35, 8.23 | 155 | 28.0 | 64 / 1 / 0 | 0 | 39720 (3310) | 0 (0; 0.0 of 256.5) | 20.16 (bugfix-python-affine-cipher, 1) | 421.7 (35143) | 16.11 | 331.7 / 387.0 / 305.2 |
| new | 12 / 12 | 22.3 | 1.1 | 3.07, 8.02 | 154 | 27.6 | 64 / 2 / 0 | 0 | 38569 (3214) | 0 (0; 0.0 of 249.9) | 19.81 (bugfix-python-affine-cipher, 1) | 460.3 (38358) | 15.77 | 331.9 / 388.9 / 304.7 |
| ref2 | 12 / 12 | 15.6 | 1.1 | 2.39, 8.39 | 158 | 28.6 | 62 / 0 / 0 | 0 | 39831 (3319) | 0 (0; 0.0 of 252.1) | 20.07 (bugfix-python-affine-cipher, 1) | 326.9 (27242) | 17.51 | 332.3 / 389.4 / 305.9 |
| new2 | 12 / 12 | 24.5 | 1.5 | 2.37, 7.97 | 151 | 28.5 | 62 / 0 / 0 | 0 | 36155 (3013) | 330 (2; 4.9 of 238.9) | 19.61 (bugfix-python-affine-cipher, 1) | 504.6 (42053) | 14.74 | 332.5 / 386.5 / 305.4 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- new against ref: 22.3 against 20.4 minutes in all (0.91× faster), per task 1.03× (geometric mean, range 0.22–3.45); passed 12 against 12
- ref2 against ref: 15.6 against 20.4 minutes in all (1.31× faster), per task 1.22× (geometric mean, range 0.76–2.69); passed 12 against 12
- new2 against ref: 24.5 against 20.4 minutes in all (0.83× faster), per task 0.89× (geometric mean, range 0.26–1.85); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- ref: graph reallocations 0 of 69 requests (0 same size, 0 changed)
- new: graph reallocations 0 of 70 requests (0 same size, 0 changed)
- ref2: graph reallocations 0 of 65 requests (0 same size, 0 changed)
- new2: graph reallocations 0 of 68 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | ref: tasks, TTFT s, new prompt tokens | new: tasks, TTFT s, new prompt tokens | ref2: tasks, TTFT s, new prompt tokens | new2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.02, 789 | 12, 4.94, 789 | 12, 4.92, 789 | 12, 4.81, 789 |
| 2 | 12, 8.08, 1442 | 12, 7.89, 1440 | 12, 8.33, 1648 | 12, 7.94, 1574 |
| 3 | 12, 3.49, 384 | 12, 3.18, 389 | 12, 2.37, 298 | 12, 2.83, 372 |
| 4 | 12, 1.07, 30 | 12, 1.09, 32 | 12, 1.07, 31 | 12, 1.07, 31 |
| 5 | 12, 1.17, 35 | 11, 1.68, 86 | 11, 1.84, 133 | 12, 1.62, 84 |
| 6 | 4, 2.08, 198 | 4, 1.52, 114 | 2, 2.41, 218 | 5, 1.79, 95 |
| 7 | 1, 2.05, 193 | 3, 1.14, 36 | 1, 2.40, 293 | 2, 2.21, 204 |
| 8 | 1, 1.94, 151 | 1, 1.09, 32 | 1, 1.01, 26 | 1, 1.89, 155 |
| 9 | 1, 1.13, 32 | 1, 3.08, 352 | 1, 1.15, 33 | 0, —, — |
| 10 | 1, 1.53, 58 | 1, 1.15, 31 | 1, 1.74, 86 | 0, —, — |
| 11 | 1, 1.07, 26 | 1, 2.11, 230 | 0, —, — | 0, —, — |
