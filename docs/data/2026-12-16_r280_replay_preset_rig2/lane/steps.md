## The step, ms (each load by value)

| depth | pass | ref (ref1, ref2) | rp (rp1, rp2) |
|---|---:|---|---|
| 0 | 1 | 101.57, 102.63 | 99.76, 100.08 |
| 0 | 2 | 96.50, 97.11 | 93.64, 93.38 |
| 16,384 | 1 | 112.39, 112.30 | 113.26, 109.38 |
| 16,384 | 2 | 108.60, 108.49 | 105.49, 105.33 |

## The arms against each other (means' difference, ms a step)

| depth | pass | pair | difference | spread | class |
|---|---:|---|---:|---:|---|
| 0 | 1 | rp − ref | -2.18 | 1.06 | gain |
| 0 | 2 | rp − ref | -3.30 | 0.61 | gain |
| 16,384 | 1 | rp − ref | -1.02 | 3.88 | negligible |
| 16,384 | 2 | rp − ref | -3.13 | 0.17 | gain |

## Tokens a step, drafted / accepted (each load by value)

| depth | pass | ref | rp |
|---|---:|---|---|
| 0 | 1 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 0 | 2 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 16,384 | 1 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |
| 16,384 | 2 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |

## The greedy token ids (one letter per distinct md5)

| depth | pass | ref1 | rp1 | rp2 | ref2 | md5s |
|---|---:|---|---|---|---|---|
| 0 | 1 | A | A | A | A | A `0d1121be` |
| 0 | 2 | A | A | A | A | A `0d1121be` |
| 16,384 | 1 | A | A | A | A | A `41cfc791` |
| 16,384 | 2 | A | A | A | A | A `41cfc791` |
