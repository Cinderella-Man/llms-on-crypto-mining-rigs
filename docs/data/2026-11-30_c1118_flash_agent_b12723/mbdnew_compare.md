12 scored attempts, arms mbdnew; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | mbdnew: result, min, turns, tool calls |
|---|---|
| bugfix-python-affine-cipher | pass, 1.4, 6, 5 / 0 / 0 |
| bugfix-javascript-space-age | pass, 0.6, 5, 4 / 0 / 0 |
| bugfix-python-phone-number | pass, 1.2, 6, 6 / 0 / 0 |
| bugfix-javascript-triangle | pass, 0.7, 5, 4 / 0 / 0 |
| bugfix-python-variable-length-quantity | pass, 2.6, 5, 5 / 0 / 0 |
| bugfix-javascript-phone-number | pass, 0.8, 5, 4 / 0 / 0 |
| bugfix-python-list-ops | pass, 2.2, 5, 5 / 0 / 0 |
| bugfix-javascript-grade-school | pass, 0.7, 5, 4 / 0 / 0 |
| bugfix-python-scale-generator | pass, 4.1, 6, 6 / 0 / 0 |
| bugfix-javascript-complex-numbers | pass, 0.7, 5, 5 / 0 / 0 |
| bugfix-python-pig-latin | pass, 1.7, 5, 5 / 0 / 0 |
| bugfix-javascript-variable-length-quantity | pass, 2.7, 7, 7 / 0 / 0 |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways | prompt tokens read (per task) | reply tokens re-read (turns; their prompt s of all prompt s) | longest first-token wait s (task, turn) | card energy kJ (J a task) | J a generated token | W generating / reading the prompt / idle (all cards) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mbdnew | 12 / 12 | 19.3 | 1.3 | 3.14, 8.30 | 157 | 29.3 | 60 / 0 / 0 | 0 | 39762 (3314) | 0 (0; 0.0 of 252.5) | 19.45 (bugfix-python-affine-cipher, 1) | 397.5 (33122) | 15.49 | 328.8 / 388.0 / 302.0 |

Card energy (FN101): all cards' power from the rig's card log, over each arm's session window (its first request to its last request's end, as the proxy logged them); J a task and J a generated token divide that energy; the watts are the cards' sum while generating (first token to end), reading the prompt (start to first token) and idle between turns (the rest of the window).

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- mbdnew: graph reallocations 0 of 65 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | mbdnew: tasks, TTFT s, new prompt tokens |
|---|---|
| 1 | 12, 4.97, 789 |
| 2 | 12, 8.23, 1648 |
| 3 | 12, 2.77, 338 |
| 4 | 12, 1.07, 30 |
| 5 | 12, 1.71, 102 |
| 6 | 4, 1.57, 85 |
| 7 | 1, 3.18, 363 |
