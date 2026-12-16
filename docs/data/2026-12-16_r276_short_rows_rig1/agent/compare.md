48 scored attempts, arms ref, short, ref2, short2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | ref: result, min, turns, tool calls | short: result, min, turns, tool calls | ref2: result, min, turns, tool calls | short2: result, min, turns, tool calls | time ref / short | time ref / ref2 | time ref / short2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 1.8, 5, 5 / 0 / 0 | pass, 1.5, 6, 6 / 1 / 0 | pass, 2.2, 8, 8 / 1 / 0 | pass, 1.5, 6, 5 / 0 / 0 | 1.24× | 0.85× | 1.25× |
| bugfix-javascript-space-age | pass, 1.4, 7, 6 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 2.29× | 2.19× | 2.15× |
| bugfix-python-phone-number | pass, 1.1, 5, 5 / 0 / 0 | pass, 1.1, 6, 6 / 0 / 0 | pass, 0.9, 6, 5 / 0 / 0 | pass, 1.2, 6, 6 / 0 / 0 | 0.98× | 1.19× | 0.89× |
| bugfix-javascript-triangle | pass, 0.8, 5, 4 / 0 / 0 | pass, 1.3, 8, 7 / 1 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.64× | 1.23× | 1.16× |
| bugfix-python-variable-length-quantity | pass, 1.8, 5, 5 / 0 / 0 | pass, 1.5, 6, 6 / 0 / 0 | pass, 4.5, 5, 5 / 0 / 0 | pass, 4.8, 5, 5 / 0 / 0 | 1.18× | 0.40× | 0.38× |
| bugfix-javascript-phone-number | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.93× | 1.00× | 1.05× |
| bugfix-python-list-ops | pass, 1.1, 5, 5 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 1.3, 5, 5 / 0 / 0 | pass, 1.9, 6, 6 / 0 / 0 | 0.81× | 0.84× | 0.58× |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.98× | 1.03× | 1.06× |
| bugfix-python-scale-generator | pass, 5.2, 5, 5 / 0 / 0 | pass, 3.6, 8, 8 / 0 / 0 | pass, 2.8, 5, 5 / 0 / 0 | pass, 2.6, 5, 5 / 0 / 0 | 1.44× | 1.88× | 1.98× |
| bugfix-javascript-complex-numbers | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | 1.05× | 0.69× | 1.07× |
| bugfix-python-pig-latin | pass, 3.4, 9, 9 / 1 / 0 | pass, 2.6, 6, 6 / 1 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 4.3, 16, 16 / 4 / 0 | 1.28× | 2.11× | 0.79× |
| bugfix-javascript-variable-length-quantity | pass, 4.6, 4, 3 / 0 / 0 | pass, 2.4, 10, 10 / 3 / 0 | pass, 4.5, 5, 4 / 0 / 0 | pass, 2.1, 5, 5 / 0 / 0 | 1.92× | 1.01× | 2.17× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ref | 12 / 12 | 23.2 | 1.3 | 2.33, 8.04 | 149 | 27.6 | 59 / 1 / 0 | 0 | 34313 (2859) | 0 (0; 0.0 of 229.9) | 19.71 (bugfix-python-affine-cipher, 1) | 482.4 (40202) | 15.38 | 335.4 / 389.9 / 308.2 |
| short | 12 / 12 | 18.1 | 1.3 | 2.37, 8.01 | 151 | 27.8 | 71 / 6 / 0 | 0 | 39032 (3253) | 0 (0; 0.0 of 257.8) | 19.61 (bugfix-python-affine-cipher, 1) | 380.6 (31720) | 17.22 | 336.0 / 391.6 / 309.2 |
| ref2 | 12 / 12 | 21.4 | 1.1 | 2.42, 7.92 | 158 | 28.9 | 58 / 1 / 0 | 0 | 37177 (3098) | 0 (0; 0.0 of 234.7) | 19.22 (bugfix-python-affine-cipher, 1) | 446.6 (37214) | 15.15 | 336.2 / 392.8 / 309.8 |
| short2 | 12 / 12 | 21.7 | 1.3 | 2.24, 7.95 | 150 | 28.6 | 68 / 4 / 0 | 0 | 37277 (3106) | 225 (1; 2.2 of 248.1) | 19.71 (bugfix-python-affine-cipher, 1) | 445.8 (37147) | 15.21 | 331.5 / 383.6 / 304.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- short against ref: 18.1 against 23.2 minutes in all (1.29× faster), per task 1.16× (geometric mean, range 0.64–2.29); passed 12 against 12
- ref2 against ref: 21.4 against 23.2 minutes in all (1.09× faster), per task 1.08× (geometric mean, range 0.40–2.19); passed 12 against 12
- short2 against ref: 21.7 against 23.2 minutes in all (1.07× faster), per task 1.08× (geometric mean, range 0.38–2.17); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- ref: graph reallocations 0 of 65 requests (0 same size, 0 changed)
- short: graph reallocations 0 of 76 requests (0 same size, 0 changed)
- ref2: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- short2: graph reallocations 0 of 74 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | ref: tasks, TTFT s, new prompt tokens | short: tasks, TTFT s, new prompt tokens | ref2: tasks, TTFT s, new prompt tokens | short2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 4.92, 789 | 12, 4.85, 789 | 12, 4.81, 789 | 12, 4.83, 789 |
| 2 | 12, 7.96, 1282 | 12, 8.05, 1574 | 12, 7.89, 1574 | 12, 8.00, 1618 |
| 3 | 12, 2.45, 308 | 12, 2.86, 340 | 12, 2.59, 314 | 12, 3.17, 348 |
| 4 | 12, 1.05, 31 | 12, 1.11, 31 | 12, 1.10, 32 | 12, 1.05, 31 |
| 5 | 11, 1.58, 66 | 12, 1.72, 106 | 12, 1.78, 102 | 12, 1.70, 88 |
| 6 | 2, 1.47, 70 | 8, 1.76, 116 | 2, 1.51, 83 | 4, 1.72, 128 |
| 7 | 2, 2.00, 197 | 3, 1.23, 36 | 1, 1.22, 32 | 1, 1.25, 42 |
| 8 | 1, 1.08, 32 | 3, 2.35, 247 | 1, 1.58, 55 | 1, 1.69, 70 |
| 9 | 1, 3.09, 369 | 1, 2.33, 288 | 0, —, — | 1, 0.97, 22 |
| 10 | 0, —, — | 1, 0.91, 21 | 0, —, — | 1, 1.33, 51 |
| 11 | 0, —, — | 0, —, — | 0, —, — | 1, 0.95, 23 |
| 12 | 0, —, — | 0, —, — | 0, —, — | 1, 1.15, 43 |
| 13 | 0, —, — | 0, —, — | 0, —, — | 1, 1.11, 32 |
| 14 | 0, —, — | 0, —, — | 0, —, — | 1, 3.09, 337 |
| 15 | 0, —, — | 0, —, — | 0, —, — | 1, 1.12, 32 |
| 16 | 0, —, — | 0, —, — | 0, —, — | 1, 2.29, 273 |
