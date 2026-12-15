48 scored attempts, arms pre, hcf, pre2, hcf2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | hcf: result, min, turns, tool calls | pre2: result, min, turns, tool calls | hcf2: result, min, turns, tool calls | time pre / hcf | time pre / pre2 | time pre / hcf2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 3.0, 7, 7 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 2.6, 6, 6 / 0 / 0 | pass, 3.0, 8, 8 / 1 / 0 | 2.07× | 1.19× | 1.01× |
| bugfix-javascript-space-age | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.9, 5, 4 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | 0.99× | 0.75× | 0.94× |
| bugfix-python-phone-number | pass, 1.3, 7, 7 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 1.11× | 1.96× | 1.43× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 0.95× | 1.08× | 0.91× |
| bugfix-python-variable-length-quantity | pass, 2.6, 5, 5 / 0 / 0 | pass, 2.7, 6, 6 / 0 / 0 | pass, 1.2, 6, 6 / 0 / 0 | pass, 1.6, 8, 7 / 0 / 0 | 0.93× | 2.22× | 1.65× |
| bugfix-javascript-phone-number | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 1.3, 7, 6 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | 0.98× | 0.62× | 0.98× |
| bugfix-python-list-ops | pass, 2.2, 7, 7 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | 1.37× | 1.42× | 1.25× |
| bugfix-javascript-grade-school | pass, 0.9, 6, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 1.0, 7, 6 / 0 / 0 | 1.31× | 1.27× | 0.91× |
| bugfix-python-scale-generator | pass, 1.9, 5, 5 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 2.5, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | 1.15× | 0.76× | 1.26× |
| bugfix-javascript-complex-numbers | pass, 0.9, 5, 5 / 0 / 0 | pass, 1.0, 5, 5 / 0 / 0 | pass, 1.1, 5, 4 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | 0.87× | 0.79× | 1.30× |
| bugfix-python-pig-latin | pass, 1.7, 5, 5 / 0 / 0 | pass, 2.3, 5, 5 / 0 / 0 | pass, 1.4, 5, 5 / 0 / 0 | pass, 1.5, 5, 5 / 0 / 0 | 0.76× | 1.20× | 1.17× |
| bugfix-javascript-variable-length-quantity | pass, 1.1, 5, 6 / 0 / 0 | pass, 1.4, 6, 6 / 0 / 0 | pass, 3.8, 5, 5 / 0 / 0 | pass, 5.6, 6, 6 / 0 / 0 | 0.81× | 0.30× | 0.20× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 17.8 | 1.2 | 2.49, 8.61 | 156 | 28.9 | 64 / 0 / 0 | 0 | 40299 (3358) | 0 (0; 0.0 of 258.4) | 19.75 (bugfix-python-affine-cipher, 1) | 375.9 (31326) | 16.75 | 336.5 / 394.4 / 310.1 |
| hcf | 12 / 12 | 16.2 | 1.3 | 2.39, 8.34 | 154 | 27.9 | 58 / 0 / 0 | 0 | 36496 (3041) | 0 (0; 0.0 of 237.1) | 20.11 (bugfix-python-affine-cipher, 1) | 342.8 (28564) | 17.48 | 336.6 / 392.2 / 308.9 |
| pre2 | 12 / 12 | 18.3 | 1.2 | 2.67, 8.38 | 154 | 29.1 | 59 / 0 / 0 | 0 | 37922 (3160) | 0 (0; 0.0 of 246.6) | 19.67 (bugfix-python-affine-cipher, 1) | 386.4 (32200) | 16.09 | 336.4 / 393.7 / 309.6 |
| hcf2 | 12 / 12 | 19.7 | 1.2 | 2.40, 8.42 | 147 | 27.9 | 65 / 1 / 0 | 0 | 37104 (3092) | 0 (0; 0.0 of 253.0) | 19.86 (bugfix-python-affine-cipher, 1) | 413.3 (34440) | 16.47 | 336.2 / 391.2 / 310.1 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- hcf against pre: 16.2 against 17.8 minutes in all (1.10× faster), per task 1.07× (geometric mean, range 0.76–2.07); passed 12 against 12
- pre2 against pre: 18.3 against 17.8 minutes in all (0.97× faster), per task 1.00× (geometric mean, range 0.30–2.22); passed 12 against 12
- hcf2 against pre: 19.7 against 17.8 minutes in all (0.90× faster), per task 0.99× (geometric mean, range 0.20–1.65); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 67 requests (0 same size, 0 changed)
- hcf: graph reallocations 0 of 62 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- hcf2: graph reallocations 0 of 69 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | hcf: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | hcf2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.06, 789 | 12, 5.05, 789 | 12, 4.96, 789 | 12, 4.96, 789 |
| 2 | 12, 8.18, 1502 | 12, 8.28, 1648 | 12, 8.36, 1648 | 12, 8.32, 1442 |
| 3 | 12, 2.84, 320 | 12, 2.80, 319 | 12, 2.49, 316 | 12, 3.33, 368 |
| 4 | 12, 1.06, 32 | 12, 1.06, 30 | 12, 1.08, 31 | 12, 1.07, 31 |
| 5 | 12, 1.78, 110 | 12, 1.73, 93 | 12, 1.74, 89 | 12, 1.71, 94 |
| 6 | 4, 1.28, 34 | 2, 1.46, 71 | 3, 1.33, 46 | 4, 1.45, 68 |
| 7 | 3, 2.34, 301 | 0, —, — | 1, 2.50, 322 | 3, 2.02, 178 |
| 8 | 0, —, — | 0, —, — | 0, —, — | 2, 2.29, 226 |
