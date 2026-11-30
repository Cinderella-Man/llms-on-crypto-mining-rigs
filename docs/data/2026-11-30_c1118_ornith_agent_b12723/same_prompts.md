| task | turn | prompt tokens read | from the cache | o5new prompt ms | o5ref prompt ms |
|---|---:|---:|---:|---:|---:|
| bugfix-javascript-complex-numbers | 1 | 896 | 1511 | 8167.3 | 8159.4 |
| bugfix-javascript-complex-numbers | 2 | 3068 | 2470 | 15514.2 | 15472.9 |
| bugfix-javascript-grade-school | 1 | 403 | 1511 | 6615.0 | 6391.6 |
| bugfix-javascript-grade-school | 2 | 1750 | 1980 | 10334.2 | 10328.8 |
| bugfix-javascript-phone-number | 1 | 610 | 1511 | 7885.8 | 7874.9 |
| bugfix-javascript-phone-number | 2 | 1455 | 2188 | 9574.6 | 9561.9 |
| bugfix-javascript-space-age | 1 | 803 | 1511 | 8079.8 | 8090.6 |
| bugfix-javascript-space-age | 2 | 642 | 2376 | 7901.7 | 7905.4 |
| bugfix-javascript-triangle | 1 | 430 | 1511 | 6845.8 | 6803.7 |
| bugfix-javascript-triangle | 2 | 1358 | 2004 | 9369.7 | 9333.7 |
| bugfix-javascript-variable-length-quantity | 1 | 577 | 1511 | 7812.4 | 7785.4 |
| bugfix-javascript-variable-length-quantity | 2 | 2065 | 2158 | 11005.9 | 11019.8 |
| bugfix-python-affine-cipher | 1 | 2742 | 0 | 25426.8 | 25910.4 |
| bugfix-python-list-ops | 1 | 441 | 1511 | 6758.9 | 6635.5 |
| bugfix-python-list-ops | 2 | 1415 | 2016 | 9478.3 | 9452.2 |
| bugfix-python-phone-number | 1 | 1130 | 1511 | 8859.2 | 8839.2 |
| bugfix-python-phone-number | 2 | 1906 | 2703 | 10772.9 | 10763.0 |
| bugfix-python-pig-latin | 1 | 775 | 1511 | 7977.5 | 7967.0 |
| bugfix-python-scale-generator | 1 | 1086 | 1511 | 8742.2 | 8744.4 |
| bugfix-python-scale-generator | 2 | 1448 | 2659 | 9615.8 | 9602.1 |
| bugfix-python-variable-length-quantity | 1 | 815 | 1511 | 8034.6 | 8005.7 |
| **all 21 matched requests** | | 25815 | | **204772.4** (126.1 tok/s) | **204647.5** (126.1 tok/s) |
| **of them, the 12 first turns** | | 10708 | | **111205.2** (96.3 tok/s) | **111207.9** (96.3 tok/s) |

| run | requests | tokens generated | decode s | generation tok/s |
|---|---:|---:|---:|---:|
| o5new | 63 | 22717 | 1226.7 | 18.52 |
| o5ref | 65 | 33491 | 1835.1 | 18.25 |
