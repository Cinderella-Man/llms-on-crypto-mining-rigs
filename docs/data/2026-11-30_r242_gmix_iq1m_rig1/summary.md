| lane | prime | tokens read | micro-batches (card 0) | `pmix` plain ms (tok/s) | `gmix` plain ms (tok/s) | gap ms | GPU difference at f | pipeline loss | iq1_m gate/up at f | iq2_s gate/up at f | iq2_xs gate/up at f | iq2_xxs gate/up at f | IQ1_M kernel at Q2_0's rate, no host wait (est.) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | prime d8192 | 8,128 | 17 | 37,372.9 (217.5) | 37,104.4 (219.1) | -268.5 (-0.7 %) | +745 | -1,013 | +46 | +84 | +169 | +118 | -968 (360.3 % of the gap) |
| 1 | prime d9216 | 1,540 | 4 | 8,903.8 (173.0) | 9,146.6 (168.4) | +242.8 (+2.7 %) | +266 | -23 | +12 | +23 | +40 | +27 | -11 (-4.6 % of the gap) |
| 2 | prime d8192 | 8,128 | 17 | 36,916.3 (220.2) | 37,756.9 (215.3) | +840.7 (+2.3 %) | +850 | -10 | +42 | +83 | +170 | +112 | +32 (3.8 % of the gap) |
| 2 | prime d8704 | 1,028 | 17 | 6,648.9 (154.6) | 6,805.4 (151.1) | +156.6 (+2.4 %) | +320 | -163 | +10 | +38 | +68 | +108 | -153 (-97.9 % of the gap) |
