12 scored attempts, arms o5ref; 0 infrastructure tries re-run, 0 attempts given up; per-request rows in res/turns.csv

### Per task

Minutes from pi's start to its exit; tool calls: all / failed (the tool returned an error) / malformed (unknown tool, arguments that fail the schema, or call markup in the text).

| task | o5ref: result, min, turns, tool calls |
|---|---|
| bugfix-python-affine-cipher | pass, 2.0, 5, 5 / 0 / 0 |
| bugfix-javascript-space-age | pass, 0.8, 4, 4 / 0 / 0 |
| bugfix-python-phone-number | pass, 2.1, 5, 5 / 0 / 0 |
| bugfix-javascript-triangle | pass, 1.0, 4, 4 / 0 / 0 |
| bugfix-python-variable-length-quantity | pass, 2.0, 6, 6 / 0 / 0 |
| bugfix-javascript-phone-number | pass, 1.1, 4, 4 / 0 / 0 |
| bugfix-python-list-ops | pass, 5.4, 5, 5 / 0 / 0 |
| bugfix-javascript-grade-school | pass, 0.9, 4, 4 / 0 / 0 |
| bugfix-python-scale-generator | pass, 7.0, 10, 10 / 1 / 0 |
| bugfix-javascript-complex-numbers | pass, 1.4, 5, 5 / 0 / 0 |
| bugfix-python-pig-latin | pass, 1.7, 5, 5 / 0 / 0 |
| bugfix-javascript-variable-length-quantity | runaway (time), 12.0, 9, 9 / 0 / 0 |

### Per arm

| arm | tasks passed | minutes, all tasks | minutes per task (median) | TTFT per turn s (median, p90) | prompt tok/s | generation tok/s | tool calls / failed / malformed | runaways |
|---|---|---|---|---|---|---|---|---|
| o5ref | 12 / 12 | 37.5 | 1.8 | 6.55, 9.67 | 100 | 18.3 | 66 / 1 / 0 | 1 |

Graph reallocations of the target in each arm's server logs (C804): an arm is marked `reallocates` where another arm's logs have none.

- o5ref: graph reallocations 0 of 65 requests (0 same size, 0 changed)

### Time to first token per turn

Median over tasks of the seconds from the request to its first token as the client sees it (network included), and of the prompt tokens the server processed for it (the rest came from its cache).

| turn | o5ref: tasks, TTFT s, new prompt tokens |
|---|---|
| 1 | 12, 8.05, 789 |
| 2 | 12, 9.64, 1452 |
| 3 | 12, 7.19, 386 |
| 4 | 12, 1.32, 32 |
| 5 | 8, 1.39, 36 |
| 6 | 3, 2.82, 102 |
| 7 | 2, 1.57, 36 |
| 8 | 2, 6.74, 304 |
| 9 | 2, 2.59, 28 |
| 10 | 1, 1.45, 36 |
