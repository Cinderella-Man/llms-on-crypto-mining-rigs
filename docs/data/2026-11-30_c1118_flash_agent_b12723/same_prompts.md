| task | turn | prompt tokens read | from the cache | mbd prompt ms | mbd2 prompt ms | mbdnew prompt ms |
|---|---:|---:|---:|---:|---:|---:|
| bugfix-javascript-complex-numbers | 1 | 896 | 1549 | 5259.5 | 5210.5 | 5271.4 |
| bugfix-javascript-grade-school | 1 | 403 | 1549 | 3117.8 | 3213.1 | 3176.7 |
| bugfix-javascript-phone-number | 1 | 610 | 1549 | 3908.4 | 3978.3 | 3892.1 |
| bugfix-javascript-space-age | 1 | 803 | 1549 | 5074.1 | 5095.6 | 4996.8 |
| bugfix-javascript-triangle | 1 | 430 | 1549 | 3273.3 | 3308.3 | 3278.6 |
| bugfix-javascript-triangle | 2 | 1705 | 2031 | 8193.5 | 8299.6 | 8124.8 |
| bugfix-javascript-variable-length-quantity | 1 | 577 | 1549 | 3605.1 | 3675.9 | 3583.6 |
| bugfix-python-affine-cipher | 1 | 2780 | 0 | 19513.2 | 19423.3 | 19415.5 |
| bugfix-python-list-ops | 1 | 441 | 1549 | 3191.8 | 3150.7 | 3172.3 |
| bugfix-python-phone-number | 1 | 1130 | 1549 | 6853.1 | 7161.7 | 6571.0 |
| bugfix-python-pig-latin | 1 | 775 | 1549 | 4786.3 | 4807.0 | 4821.2 |
| bugfix-python-scale-generator | 1 | 1086 | 1549 | 6367.3 | 6392.2 | 6445.6 |
| bugfix-python-variable-length-quantity | 1 | 815 | 1549 | 4922.7 | 5011.9 | 5082.5 |
| **all 13 matched requests** | | 12451 | | **78066.0** (159.5 tok/s) | **78728.1** (158.2 tok/s) | **77832.1** (160.0 tok/s) |
| **of them, the 12 first turns** | | 10746 | | **69872.6** (153.8 tok/s) | **70428.5** (152.6 tok/s) | **69707.3** (154.2 tok/s) |

| run | requests | tokens generated | decode s | generation tok/s |
|---|---:|---:|---:|---:|
| mbd | 68 | 25828 | 880.7 | 29.33 |
| mbd2 | 62 | 18584 | 644.7 | 28.83 |
| mbdnew | 65 | 25659 | 876.7 | 29.27 |
