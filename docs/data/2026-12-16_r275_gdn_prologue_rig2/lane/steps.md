## The step, ms (each load by value)

| depth | pass | gref (gref1, gref2) | gpro (gpro) | gpro0 (gpro0) | grp (grp) | grpro (grpro) | dref (dref1) | dpro (dpro) | dnf (dnf) | dnfpro (dnfpro) |
|---|---:|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 132.37, 129.92 | 129.32 | 132.06 | 130.54 | 139.36 | 79.49 | 75.21 | 77.16 | 76.61 |
| 0 | 2 | 124.91, 125.38 | 125.56 | 137.60 | 125.93 | 126.24 | 75.22 | 75.22 | 76.93 | 77.03 |

## The arms against each other (means' difference, ms a step)

| depth | pass | pair | difference | spread | class |
|---|---:|---|---:|---:|---|
| 0 | 1 | gpro − gref | -1.82 | 2.45 | negligible |
| 0 | 1 | gpro0 − gref | +0.91 | 2.45 | negligible |
| 0 | 1 | grp − gref | -0.60 | 2.45 | negligible |
| 0 | 1 | grpro − gref | +8.21 | 2.45 | loss |
| 0 | 1 | grpro − grp | +8.82 | 0.00 | loss |
| 0 | 1 | dpro − dref | -4.28 | 0.00 | gain |
| 0 | 1 | dnf − dref | -2.33 | 0.00 | gain |
| 0 | 1 | dnfpro − dref | -2.88 | 0.00 | gain |
| 0 | 1 | dnfpro − dnf | -0.54 | 0.00 | gain |
| 0 | 2 | gpro − gref | +0.41 | 0.47 | negligible |
| 0 | 2 | gpro0 − gref | +12.45 | 0.47 | loss |
| 0 | 2 | grp − gref | +0.78 | 0.47 | loss |
| 0 | 2 | grpro − gref | +1.09 | 0.47 | loss |
| 0 | 2 | grpro − grp | +0.31 | 0.00 | loss |
| 0 | 2 | dpro − dref | -0.01 | 0.00 | gain |
| 0 | 2 | dnf − dref | +1.71 | 0.00 | loss |
| 0 | 2 | dnfpro − dref | +1.81 | 0.00 | loss |
| 0 | 2 | dnfpro − dnf | +0.10 | 0.00 | loss |

## Tokens a step, drafted / accepted (each load by value)

| depth | pass | gref | gpro | gpro0 | grp | grpro | dref | dpro | dnf | dnfpro |
|---|---:|---|---|---|---|---|---|---|---|---|
| 0 | 1 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 1.000 (0/0) | 1.000 (0/0) | 1.000 (0/0) | 1.000 (0/0) |
| 0 | 2 | 2.783 (269/164), 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 2.783 (269/164) | 1.000 (0/0) | 1.000 (0/0) | 1.000 (0/0) | 1.000 (0/0) |

## The greedy token ids (one letter per distinct md5)

| depth | pass | gref1 | gpro | gpro0 | grp | grpro | gref2 | dref1 | dpro | dnf | dnfpro | md5s |
|---|---:|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 1 | A | A | A | A | A | A | B | B | B | B | A `0d1121be`, B `30870817` |
| 0 | 2 | A | A | A | A | A | A | B | B | B | B | A `0d1121be`, B `30870817` |
