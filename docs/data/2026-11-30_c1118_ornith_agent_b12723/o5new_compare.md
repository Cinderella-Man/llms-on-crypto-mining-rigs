12 scored attempts, arms o5new; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | o5new: result, min, turns, tool calls |
|---|---|
| bugfix-python-affine-cipher | pass, 2.0, 7, 7 / 1 / 0 |
| bugfix-javascript-space-age | pass, 1.0, 4, 4 / 0 / 0 |
| bugfix-python-phone-number | pass, 2.1, 5, 5 / 0 / 0 |
| bugfix-javascript-triangle | pass, 1.0, 4, 4 / 0 / 0 |
| bugfix-python-variable-length-quantity | pass, 2.0, 6, 6 / 0 / 0 |
| bugfix-javascript-phone-number | pass, 1.3, 5, 5 / 0 / 0 |
| bugfix-python-list-ops | pass, 1.3, 4, 4 / 0 / 0 |
| bugfix-javascript-grade-school | pass, 0.9, 4, 4 / 0 / 0 |
| bugfix-python-scale-generator | pass, 7.5, 5, 5 / 0 / 0 |
| bugfix-javascript-complex-numbers | pass, 1.1, 4, 4 / 0 / 0 |
| bugfix-python-pig-latin | pass, 3.8, 8, 8 / 1 / 0 |
| bugfix-javascript-variable-length-quantity | pass, 2.9, 7, 7 / 0 / 0 |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways |
|---|---|---|---|---|---|---|---|---|
| o5new | 12 / 12 | 26.8 | 1.6 | 6.09, 9.69 | 101 | 18.5 | 63 / 2 / 0 | 0 |

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- o5new: graph reallocations 0 of 63 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | o5new: tasks, TTFT s, new prompt tokens |
|---|---|
| 1 | 12, 8.08, 789 |
| 2 | 12, 9.66, 1452 |
| 3 | 12, 5.51, 300 |
| 4 | 12, 1.50, 40 |
| 5 | 7, 1.43, 36 |
| 6 | 4, 1.34, 34 |
| 7 | 3, 1.35, 35 |
| 8 | 1, 1.36, 36 |
