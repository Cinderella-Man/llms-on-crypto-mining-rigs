## 1. The lookahead's /metrics counters per task (first attempts)

| run | task | windows | held | dropped | verify_steps | accepted | tokens |
|---|---|---:|---:|---:|---:|---:|---:|
| pre | bugfix-javascript-complex-numbers | 0 | 0 | 0 | 222 | 518 | 742 |
| pre | bugfix-javascript-grade-school | 0 | 0 | 0 | 251 | 589 | 843 |
| pre | bugfix-javascript-phone-number | 0 | 0 | 0 | 166 | 407 | 577 |
| pre | bugfix-javascript-space-age | 0 | 0 | 0 | 176 | 424 | 602 |
| pre | bugfix-javascript-triangle | 0 | 0 | 0 | 194 | 457 | 655 |
| pre | bugfix-javascript-variable-length-quantity | 0 | 0 | 0 | 2448 | 5913 | 8363 |
| pre | bugfix-python-affine-cipher | 0 | 0 | 0 | 701 | 1601 | 2308 |
| pre | bugfix-python-list-ops | 0 | 0 | 0 | 894 | 1964 | 2863 |
| pre | bugfix-python-phone-number | 0 | 0 | 0 | 181 | 424 | 608 |
| pre | bugfix-python-pig-latin | 0 | 0 | 0 | 765 | 1639 | 2408 |
| pre | bugfix-python-scale-generator | 0 | 0 | 0 | 6078 | 13146 | 19226 |
| pre | bugfix-python-variable-length-quantity | 0 | 0 | 0 | 524 | 1196 | 1724 |
| la5 | bugfix-javascript-complex-numbers | 85 | 63 | 22 | 135 | 506 | 646 |
| la5 | bugfix-javascript-grade-school | 93 | 71 | 22 | 134 | 572 | 711 |
| la5 | bugfix-javascript-phone-number | 124 | 94 | 30 | 246 | 833 | 1083 |
| la5 | bugfix-javascript-space-age | 73 | 56 | 17 | 139 | 508 | 651 |
| la5 | bugfix-javascript-triangle | 75 | 57 | 18 | 117 | 469 | 591 |
| la5 | bugfix-javascript-variable-length-quantity | 428 | 329 | 99 | 770 | 2834 | 3609 |
| la5 | bugfix-python-affine-cipher | 329 | 247 | 82 | 849 | 2483 | 3341 |
| la5 | bugfix-python-list-ops | 239 | 174 | 65 | 484 | 1550 | 2039 |
| la5 | bugfix-python-phone-number | 124 | 93 | 31 | 270 | 871 | 1146 |
| la5 | bugfix-python-pig-latin | 328 | 229 | 99 | 729 | 2182 | 2916 |
| la5 | bugfix-python-scale-generator | 229 | 155 | 74 | 548 | 1608 | 2161 |
| la5 | bugfix-python-variable-length-quantity | 795 | 638 | 157 | 1260 | 5153 | 6419 |
| pre2 | bugfix-javascript-complex-numbers | 0 | 0 | 0 | 133 | 323 | 461 |
| pre2 | bugfix-javascript-grade-school | 0 | 0 | 0 | 283 | 604 | 890 |
| pre2 | bugfix-javascript-phone-number | 0 | 0 | 0 | 232 | 560 | 797 |
| pre2 | bugfix-javascript-space-age | 0 | 0 | 0 | 467 | 1144 | 1615 |
| pre2 | bugfix-javascript-triangle | 0 | 0 | 0 | 214 | 505 | 723 |
| pre2 | bugfix-javascript-variable-length-quantity | 0 | 0 | 0 | 852 | 1899 | 2755 |
| pre2 | bugfix-python-affine-cipher | 0 | 0 | 0 | 464 | 992 | 1461 |
| pre2 | bugfix-python-list-ops | 0 | 0 | 0 | 575 | 1367 | 1946 |
| pre2 | bugfix-python-phone-number | 0 | 0 | 0 | 263 | 626 | 891 |
| pre2 | bugfix-python-pig-latin | 0 | 0 | 0 | 826 | 1803 | 2634 |
| pre2 | bugfix-python-scale-generator | 0 | 0 | 0 | 535 | 1213 | 1752 |
| pre2 | bugfix-python-variable-length-quantity | 0 | 0 | 0 | 626 | 1528 | 2158 |
| la52 | bugfix-javascript-complex-numbers | 90 | 72 | 18 | 132 | 565 | 701 |
| la52 | bugfix-javascript-grade-school | 71 | 51 | 20 | 119 | 430 | 554 |
| la52 | bugfix-javascript-phone-number | 102 | 73 | 29 | 170 | 594 | 769 |
| la52 | bugfix-javascript-space-age | 72 | 52 | 20 | 143 | 466 | 613 |
| la52 | bugfix-javascript-triangle | 73 | 53 | 20 | 118 | 439 | 561 |
| la52 | bugfix-javascript-variable-length-quantity | 383 | 296 | 87 | 711 | 2514 | 3229 |
| la52 | bugfix-python-affine-cipher | 480 | 332 | 148 | 1018 | 3162 | 4188 |
| la52 | bugfix-python-list-ops | 171 | 133 | 38 | 300 | 1100 | 1404 |
| la52 | bugfix-python-phone-number | 97 | 78 | 19 | 172 | 654 | 831 |
| la52 | bugfix-python-pig-latin | 240 | 159 | 81 | 503 | 1535 | 2043 |
| la52 | bugfix-python-scale-generator | 419 | 305 | 114 | 1234 | 3334 | 4573 |
| la52 | bugfix-python-variable-length-quantity | 269 | 218 | 51 | 459 | 1745 | 2209 |

| run | windows | held | dropped | verify_steps | accepted | tokens | guessed share of verify steps | held share of guesses | tokens a verify step |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| pre | 0 | 0 | 0 | 12600 | 28278 | 40919 | 0.00 % | 0.00 % | 3.244 |
| la5 | 2922 | 2206 | 716 | 5681 | 19569 | 25313 | 51.43 % | 75.50 % | 4.445 |
| pre2 | 0 | 0 | 0 | 5470 | 12564 | 18083 | 0.00 % | 0.00 % | 3.297 |
| la52 | 2467 | 1822 | 645 | 5079 | 16538 | 21675 | 48.57 % | 73.85 % | 4.256 |

## 2. The same counts from each request's timings (proxy log)

| run | requests | lookahead_n | held | dropped | requests with a guess |
|---|---:|---:|---:|---:|---:|
| pre | 58 | 0 | 0 | 0 | 0 |
| la5 | 68 | 2922 | 2206 | 716 | 68 |
| pre2 | 61 | 0 | 0 | 0 | 0 |
| la52 | 64 | 2467 | 1822 | 645 | 64 |

## 3. A guess's cost per request (least squares over a run's requests, ms)

predicted_ms = a·steps + k·steps·context_k + b·held + c·dropped

| run | requests | a (ms a step at no context) | k (ms a step per 1,000 tokens) | b (a held guess) | c (a dropped guess) | R² |
|---|---:|---:|---:|---:|---:|---:|
| pre | 57 | 111.13 | 0.211 | — | — | 1.0000 |
| la5 | 68 | 132.49 | -0.206 | +28.25 | +57.74 | 0.9998 |
| pre2 | 61 | 116.10 | -0.660 | — | — | 0.9993 |
| la52 | 64 | 123.71 | 0.805 | +35.13 | +59.61 | 0.9997 |
