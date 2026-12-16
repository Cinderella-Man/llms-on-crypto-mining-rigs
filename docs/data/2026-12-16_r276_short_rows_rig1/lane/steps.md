## The step, ms (each load by value)

| depth | pass | ref (ref1, ref2) | short (short1, short2) |
|---|---:|---|---|
| 0 | 1 | 101.89, 103.18 | 102.93, 103.24 |
| 0 | 2 | 96.75, 96.84 | 96.94, 96.85 |
| 16,384 | 1 | 116.70, 112.67 | 124.25, 112.73 |
| 16,384 | 2 | 108.86, 108.81 | 108.83, 109.17 |

## The arms against each other (means' difference, ms a step)

| depth | pass | pair | difference | spread | class |
|---|---:|---|---:|---:|---|
| 0 | 1 | short − ref | +0.55 | 1.29 | negligible |
| 0 | 2 | short − ref | +0.10 | 0.09 | loss |
| 16,384 | 1 | short − ref | +3.80 | 11.52 | negligible |
| 16,384 | 2 | short − ref | +0.17 | 0.34 | negligible |

## Tokens a step, drafted / accepted (each load by value)

| depth | pass | ref | short |
|---|---:|---|---|
| 0 | 1 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 0 | 2 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164), 2.783 (269/164) |
| 16,384 | 1 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |
| 16,384 | 2 | 3.413 (219/181), 3.413 (219/181) | 3.413 (219/181), 3.413 (219/181) |

## The greedy token ids (one letter per distinct md5)

| depth | pass | ref1 | short1 | short2 | ref2 | md5s |
|---|---:|---|---|---|---|---|
| 0 | 1 | A | A | A | A | A `0d1121be` |
| 0 | 2 | A | A | A | A | A `0d1121be` |
| 16,384 | 1 | A | A | A | A | A `41cfc791` |
| 16,384 | 2 | A | A | A | A | A `41cfc791` |
