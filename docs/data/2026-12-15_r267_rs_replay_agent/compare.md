48 scored attempts, arms pre, rsr, pre2, rsr2; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | pre: result, min, turns, tool calls | rsr: result, min, turns, tool calls | pre2: result, min, turns, tool calls | rsr2: result, min, turns, tool calls | time pre / rsr | time pre / pre2 | time pre / rsr2 |
|---|---|---|---|---|---|---|---|
| bugfix-python-affine-cipher | pass, 2.5, 8, 7 / 0 / 0 | pass, 2.1, 7, 7 / 0 / 0 | pass, 2.2, 8, 8 / 2 / 0 | pass, 1.6, 5, 5 / 0 / 0 | 1.20× | 1.13× | 1.57× |
| bugfix-javascript-space-age | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.9, 5, 4 / 0 / 0 | pass, 0.7, 6, 6 / 0 / 0 | pass, 1.5, 5, 4 / 0 / 0 | 0.74× | 1.02× | 0.45× |
| bugfix-python-phone-number | pass, 1.0, 6, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | pass, 1.1, 5, 5 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | 0.88× | 0.93× | 1.07× |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 4, 3 / 0 / 0 | pass, 0.6, 4, 3 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 1.04× | 1.08× | 0.93× |
| bugfix-python-variable-length-quantity | pass, 3.5, 6, 6 / 0 / 0 | pass, 5.2, 6, 6 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 2.6, 5, 5 / 0 / 0 | 0.67× | 2.22× | 1.34× |
| bugfix-javascript-phone-number | pass, 0.8, 5, 5 / 0 / 0 | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.8, 5, 5 / 0 / 0 | 0.98× | 1.11× | 0.99× |
| bugfix-python-list-ops | pass, 2.4, 5, 5 / 0 / 0 | pass, 1.2, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | pass, 1.8, 5, 5 / 0 / 0 | 1.97× | 1.29× | 1.34× |
| bugfix-javascript-grade-school | pass, 0.8, 5, 4 / 0 / 0 | pass, 0.8, 6, 5 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | pass, 0.7, 5, 4 / 0 / 0 | 0.95× | 1.15× | 1.14× |
| bugfix-python-scale-generator | pass, 3.8, 5, 5 / 0 / 0 | pass, 2.0, 5, 5 / 0 / 0 | pass, 7.2, 6, 6 / 0 / 0 | pass, 2.8, 5, 5 / 0 / 0 | 1.90× | 0.53× | 1.38× |
| bugfix-javascript-complex-numbers | pass, 0.6, 5, 4 / 0 / 0 | pass, 0.9, 5, 5 / 0 / 0 | pass, 0.7, 5, 5 / 0 / 0 | pass, 1.6, 7, 6 / 0 / 0 | 0.64× | 0.81× | 0.36× |
| bugfix-python-pig-latin | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.4, 6, 6 / 0 / 0 | pass, 1.6, 5, 5 / 0 / 0 | pass, 1.9, 6, 6 / 0 / 0 | 1.11× | 0.97× | 0.83× |
| bugfix-javascript-variable-length-quantity | pass, 6.7, 6, 6 / 0 / 0 | pass, 1.7, 5, 5 / 0 / 0 | pass, 1.3, 5, 5 / 0 / 0 | pass, 3.7, 7, 7 / 0 / 0 | 4.06× | 5.10× | 1.80× |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pre | 12 / 12 | 24.9 | 1.3 | 2.46, 8.37 | 149 | 29.5 | 60 / 0 / 0 | 0 | 36494 (3041) | 0 (0; 0.0 of 245.5) | 20.53 (bugfix-python-affine-cipher, 1) | 516.3 (43026) | 14.37 | 334.7 / 388.7 / 306.8 |
| rsr | 12 / 12 | 18.8 | 1.2 | 2.46, 9.08 | 154 | 29.1 | 60 / 0 / 0 | 0 | 39378 (3282) | 102 (1; 2.4 of 255.0) | 20.49 (bugfix-python-affine-cipher, 1) | 394.9 (32911) | 16.10 | 335.3 / 395.4 / 307.8 |
| pre2 | 12 / 12 | 20.2 | 1.2 | 2.44, 8.90 | 155 | 28.3 | 61 / 2 / 0 | 0 | 37860 (3155) | 0 (0; 0.0 of 244.3) | 19.96 (bugfix-python-affine-cipher, 1) | 422.7 (35228) | 15.95 | 335.4 / 393.0 / 307.4 |
| rsr2 | 12 / 12 | 20.6 | 1.6 | 3.10, 8.54 | 150 | 29.3 | 61 / 0 / 0 | 0 | 38188 (3182) | 0 (0; 0.0 of 254.3) | 20.39 (bugfix-python-affine-cipher, 1) | 431.7 (35975) | 15.40 | 335.5 / 392.3 / 307.7 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Tasks scored on every arm: 12.
- rsr against pre: 18.8 against 24.9 minutes in all (1.33× faster), per task 1.15× (geometric mean, range 0.64–4.06); passed 12 against 12
- pre2 against pre: 20.2 against 24.9 minutes in all (1.23× faster), per task 1.20× (geometric mean, range 0.53–5.10); passed 12 against 12
- rsr2 against pre: 20.6 against 24.9 minutes in all (1.21× faster), per task 1.01× (geometric mean, range 0.36–1.80); passed 12 against 12

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- pre: graph reallocations 0 of 66 requests (0 same size, 0 changed)
- rsr: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- pre2: graph reallocations 0 of 64 requests (0 same size, 0 changed)
- rsr2: graph reallocations 0 of 65 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | pre: tasks, TTFT s, new prompt tokens | rsr: tasks, TTFT s, new prompt tokens | pre2: tasks, TTFT s, new prompt tokens | rsr2: tasks, TTFT s, new prompt tokens |
|---|---|---|---|---|
| 1 | 12, 5.22, 789 | 12, 5.06, 789 | 12, 5.04, 789 | 12, 5.05, 789 |
| 2 | 12, 8.37, 1574 | 12, 8.61, 1507 | 12, 8.65, 1810 | 12, 8.26, 1443 |
| 3 | 12, 3.33, 368 | 12, 2.39, 298 | 12, 2.44, 311 | 12, 2.91, 334 |
| 4 | 12, 1.06, 31 | 12, 1.08, 32 | 12, 1.11, 32 | 12, 1.11, 30 |
| 5 | 12, 1.80, 102 | 11, 1.76, 96 | 11, 1.29, 49 | 12, 1.50, 52 |
| 6 | 4, 1.65, 126 | 4, 2.36, 256 | 3, 1.97, 150 | 3, 1.22, 33 |
| 7 | 1, 1.85, 74 | 1, 1.18, 36 | 1, 1.07, 28 | 2, 2.10, 176 |
| 8 | 1, 3.92, 344 | 0, —, — | 1, 1.68, 77 | 0, —, — |
