48 scored attempts, arms ref, rp, ref2, rp2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | ref: result, min, turns, tool calls | rp: result, min, turns, tool calls | ref2: result, min, turns, tool calls | rp2: result, min, turns, tool calls | time ref / rp | time ref / ref2 | time ref / rp2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.1, 5, 5 / 0 / 0 | pass, 1.6, 6, 5 / 0 / 0 | pass, 3.8, 8, 8 / 0 / 0 | pass, 2.6, 6, 5 / 0 / 0 | 1.34× | 0.55× | 0.80× |
| bugfix-javascript-space-age | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.77× | 0.99× | 0.95× |
| bugfix-python-phone-number | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 1.2, 6, 6 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | 0.96× | 0.65× | 0.96× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.86× | 0.97× | 1.01× |
| bugfix-python-variable-length-quantity | pass, 2.5, 6, 6 / 0 / 0 | pass, 1.4, 8, 7 / 1 / 0 | pass, 1.2, 6, 6 / 0 / 0 | pass, 12.0, 7, 7 / 0 / 0 | 1.84× | 2.05× | 0.21× |
| bugfix-javascript-phone-number | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.9, 6, 6 / 0 / 0 | pass, 0.9, 5, 4 / 0 / 0 | 1.12× | 1.03× | 0.97× |
| bugfix-python-list-ops | pass, 2.5, 7, 7 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | 1.43× | 2.37× | 2.36× |
| bugfix-javascript-grade-school | pass, 0.6, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 8, 7 / 0 / 0 | 0.93× | 0.97× | 0.76× |
| bugfix-python-scale-generator | pass, 2.1, 5, 5 / 0 / 0 | pass, 2.0, 5, 5 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | runaway (time), 12.0, 3, 3 / 0 / 0 | 1.06× | 1.34× | 0.17× |
| bugfix-javascript-complex-numbers | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | 1.20× | 1.01× | 1.08× |
| bugfix-python-pig-latin | pass, 1.6, 6, 6 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 2.3, 6, 6 / 0 / 0 | pass, 1.2, 5, 4 / 0 / 0 | 1.21× | 0.72× | 1.36× |
| bugfix-javascript-variable-length-quantity | pass, 6.4, 6, 6 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 4.2, 5, 5 / 0 / 0 | pass, 2.9, 6, 6 / 0 / 0 | 3.73× | 1.50× | 2.21× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 / 12 | 21.7 | 1.3 | 2.35, 8.65 | 161 | 29.0 | 61 / 0 / 0 | 0 | 39023 (3252) | 130 (1; 2.0 of 242.7) | 19.73 (bugfix-python-affine-cipher, 1) | 449.2 (37431) | 15.00 | 332.4 / 390.3 / 305.2 |
| rp | 12 / 12 | 14.4 | 1.1 | 2.81, 8.03 | 158 | 29.2 | 58 / 1 / 0 | 0 | 38808 (3234) | 0 (0; 0.0 of 245.8) | 19.94 (bugfix-python-affine-cipher, 1) | 302.8 (25233) | 17.63 | 332.8 / 390.1 / 305.0 |
| ref2 | 12 / 12 | 19.1 | 1.1 | 2.86, 8.39 | 161 | 28.5 | 64 / 0 / 0 | 0 | 39656 (3305) | 0 (0; 0.0 of 246.8) | 19.34 (bugfix-python-affine-cipher, 1) | 397.3 (33110) | 16.06 | 332.1 / 390.6 / 304.8 |
| rp2 | 11 / 12 | 36.5 | 1.0 | 2.82, 7.97 | 150 | 29.1 | 59 / 0 / 0 | 1 | 35572 (2964) | 0 (0; 0.0 of 237.3) | 19.79 (bugfix-python-affine-cipher, 1) | 739.6 (61636) | 13.40 | 330.7 / 386.8 / 303.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- rp against ref: 14.4 against 21.7 minutes in all (1.51× faster), per task 1.24× (geometric mean, range 0.77–3.73); passed 12 against 12
- ref2 against ref: 19.1 against 21.7 minutes in all (1.14× faster), per task 1.08× (geometric mean, range 0.55–2.37); passed 12 against 12
- rp2 against ref: 36.5 against 21.7 minutes in all (0.60× faster), per task 0.85× (geometric mean, range 0.17–2.36); passed 11 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- ref: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- rp: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- ref2: graph reallocations 0 of 67 requests (0 same size, 0 changed)
- rp2: graph reallocations 0 of 65 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | ref: tasks, TTFT s, new prompt tokens | rp: tasks, TTFT s, new prompt tokens | ref2: tasks, TTFT s, new prompt tokens | rp2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 4.87, 789 | 12, 4.94, 789 | 12, 4.94, 789 | 12, 5.02, 789 |
| 2 | 12, 8.56, 1726 | 12, 7.98, 1573 | 12, 8.21, 1726 | 12, 7.92, 1439 |
| 3 | 12, 2.79, 333 | 12, 3.30, 386 | 12, 3.15, 348 | 12, 3.35, 332 |
| 4 | 12, 1.05, 31 | 12, 1.08, 30 | 12, 1.05, 30 | 11, 1.09, 31 |
| 5 | 11, 1.49, 56 | 12, 1.66, 84 | 12, 1.66, 84 | 11, 1.21, 36 |
| 6 | 4, 2.13, 242 | 2, 1.50, 56 | 5, 1.81, 127 | 5, 1.74, 111 |
| 7 | 1, 1.42, 54 | 1, 1.76, 92 | 1, 1.52, 55 | 2, 1.60, 122 |
| 8 | 0, —, — | 1, 0.96, 24 | 1, 3.37, 349 | 1, 2.04, 140 |
