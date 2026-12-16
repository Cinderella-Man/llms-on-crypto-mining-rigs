## The step, ms (each load by value)

| depth | pass | ref (ref1, ref2) | fast (fast1, fast2) |
|---|---:|---|---|
| 0 | 1 | 103.13, 103.82 | 103.40, 103.42 |
| 0 | 2 | 98.40, 97.11 | 96.73, 96.76 |
| 16,384 | 1 | 120.32, 113.09 | 112.74, 113.03 |
| 16,384 | 2 | 109.26, 109.20 | 108.95, 108.96 |

## The arms against each other (means' difference, ms a step)

| depth | pass | pair | difference | spread | class |
|---|---:|---|---:|---:|---|
| 0 | 1 | fast − ref | -0.06 | 0.69 | negligible |
| 0 | 2 | fast − ref | -1.01 | 1.29 | negligible |
| 16,384 | 1 | fast − ref | -3.83 | 7.22 | negligible |
| 16,384 | 2 | fast − ref | -0.27 | 0.07 | gain |

## Tokens a step, drafted / accepted (each load by value)

| depth | pass | ref | fast |
|---|---:|---|---|
| 0 | 1 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 0 | 2 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 16,384 | 1 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |
| 16,384 | 2 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |

## The greedy token ids (one letter per distinct md5)

| depth | pass | ref1 | fast1 | fast2 | ref2 | md5s |
|---|---:|---|---|---|---|---|
| 0 | 1 | A | A | A | A | A `0d1121be` |
| 0 | 2 | A | A | A | A | A `0d1121be` |
| 16,384 | 1 | A | A | A | A | A `41cfc791` |
| 16,384 | 2 | A | A | A | A | A `41cfc791` |
