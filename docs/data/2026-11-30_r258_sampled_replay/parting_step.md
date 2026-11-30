# R245's parting token in R258's step dump (load `ca`; `ta`, `sa` and `cb` the same)

The sampled request at 3,328 tokens (seed 1002). Reply tokens 15 to 23 of the reply every load wrote (`8b620a4c`,
R258's four loads and five of R245's six loads on the control's kernels), and of R245's `r49a` (`7f751ff9`), which
parted at token 19:

| Token | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---|---|---|---|---|---|---|---|---|---|
| `8b620a4c` | 760 `The` | 15688 ` encode` | 709 ` function` | 682 ` has` | **264 ` a`** | 10548 ` broken` | 1103 ` list` | 59036 | 13 `.` |
| `7f751ff9` (`r49a`) | 760 | 15688 | 709 | 682 | **10548 ` broken`** | 1970 ` code` | 13 `.` | 6558 | 728 |

The two verify steps that wrote tokens 17 to 21 (each a draft of 3 tokens, `--spec-draft-n-max 3`):

| Step at token | Drafted | Taken | Draft's probabilities at the first drafted position | Target's probabilities at the first output row (temperature 1) |
|---|---|---|---|---|
| 17 (`last` 15688, position 3,344) | 709, 25, 1510 | 709, 682 (the second drafted token rejected) | 709 0.99982, 1970 0.00009 | 709 0.99996, 682 0.00002 |
| 19 (`last` 682, position 3,346) | 264, 10548, 18890 | 264, 10548, 1103 (the third rejected) | **264 0.62363, 10548 0.36811**, 18890 0.00366 | **264 0.70404, 10548 0.28876**, 449 0.00246 |

At token 19 there is no tie. The draft drew 264 (` a`), and the target kept it for certain: a drafted token stays
when the target's probability p is at least the draft's q (0.70404 at temperature 1, 0.709 once top-p 0.95 keeps the
two tokens, against 0.62363). `r49a`'s token there, 10548 (` broken`), is the second candidate of both. With these
numbers a run takes 10548 there only if its draft draws 10548 (a uniform between 0.62363 and 0.99174 where this run's
fell below 0.62363), or if the target's probability of 264 falls below the draft's, far beyond any rounding. So in
`r49a` the draft's draw, the draft's numbers or the target's numbers differed at or before this step. The card's
top-k order cannot do it here: both chains sort their candidates by logit on the host before the draw, and these two
logits are far apart.
