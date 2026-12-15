1255 evaluations on cards 0 to 8: the model's graph 0: 97, 1: 97, 2: 97, 3: 97, 4: 97, 5: 97, 6: 97, 7: 97, 8: 97; the draft's graphs 382 (card 8: 382), its last card 8
main passes per piece (cut at pauses over 3000 ms): 97; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 97 | 0 | 96 | 1: 1, 4: 95 | 92 | 101.61 | 133.17 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 18.94 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.35 |
| router | 2.35 |
| attention and recurrent projections | 22.36 |
| Gated DeltaNet state and conv | 8.68 |
| attention (FLASH_ATTN_EXT) | 0.94 |
| other ops without weights | 6.05 |
| other weights | 0.75 |
| **sum** | **75.88** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.13 |
| other ops without weights | 1.36 |
| other weights | 0.15 |
| **sum** | **7.42** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 19.77 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.88 |
| router | 2.45 |
| attention and recurrent projections | 23.19 |
| Gated DeltaNet state and conv | 8.92 |
| attention (FLASH_ATTN_EXT) | 1.02 |
| output layer | 3.13 |
| other ops without weights | 7.41 |
| other weights | 0.90 |
| **sum** | **83.30** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (92 passes) |
|---|---:|
| GATED_DELTA_NET | 8.68 |
| GDN_CONV | 0.72 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 18.94 |
| shared expert, router, hyper-connections | 18.16 |
| everything else | 29.32 |
| **sum** | **75.88** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (92 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.96 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.03 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.32 |
| **sum** | **7.42** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 92 of 92, 237 launch groups)

| Position | verify-r1 (92 passes) |
|---|---:|
| before the head's product | 3.34 |
| the head's product | 3.13 |
| after the head's product | 0.96 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (92 passes) |
|---|---:|
| SILU | 0.25 (93) |
| CONCAT | 0.15 (12) |
| CLAMP | 0.00 (1) |
| TOP_K | 0.13 (11) |
| SET_ROWS | 0.20 (50) |
| RMS_NORM | 0.97 (174) |
| REPEAT | 0.02 (2) |
| FLASH_ATTN_EXT | 0.94 (11) |
| SCALE | 1.56 (197) |
| SUM_ROWS | 0.00 (1) |
| GET_ROWS | 0.07 (12) |
| ABS | 0.00 (1) |
| DSV4_HC_PRE | 0.52 (92) |
| SGN | 0.00 (1) |
| the other 19 ops | 71.07 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (92 passes) |
|---|---:|
| SILU | 0.01 (5) |
| CONCAT | 0.00 (1) |
| TOP_K | 0.34 (5) |
| CLAMP | 0.01 (8) |
| SET_ROWS | 0.04 (14) |
| RMS_NORM | 0.06 (10) |
| SUM | 0.02 (8) |
| FLASH_ATTN_EXT | 0.08 (1) |
| SCALE | 0.09 (23) |
| GET_ROWS | 0.08 (18) |
| PAD | 0.21 (1) |
| DSV4_HC_PRE | 0.02 (4) |
| RANGE_MASK | 0.00 (1) |
| MUL_MAT | 4.83 (34) |
| the other 19 ops | 1.63 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.005 |
| 120 | `ADD node_6383` | 0.007 |
| 121 | `SCALE result_norm` | 0.005 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.127 |
| 123 | `PAD node_6386` | 0.214 |
| 124 | `FILL node_6388` | 0.010 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.007 |
| 126 | `ADD node_6392` | 0.040 |
| 127 | `TOP_K top_k` | 0.089 |
| 128 | `GET_ROWS top_k_rows` | 0.009 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.016 |
| 130 | `GET_ROWS top_p_candidates` | 0.008 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.005 |
| 132 | `SOFT_MAX top_p_softmax` | 0.006 |
| 133 | `CUMSUM top_p_cdf` | 0.005 |
| 134 | `SCALE top_p_cdf_scaled` | 0.006 |
| 135 | `STEP top_p_mask` | 0.004 |
| 136 | `SUM top_p_index_f32` | 0.007 |
| 137 | `CLAMP node_6410` | 0.003 |
| 138 | `SCALE top_p_ones` | 0.003 |
| 139 | `CPY _(copy)` | 0.004 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.004 |
| 142 | `ADD top_p_logits` | 0.002 |
| 143 | `SOFT_MAX dist_probs` | 0.003 |
| 144 | `CUMSUM dist_cumsum` | 0.004 |
| 145 | `SUB dist_cumsum` | 0.003 |
| 146 | `STEP dist_mask` | 0.002 |
| 147 | `SUM dist_index_f32` | 0.003 |
| 148 | `CLAMP node_6424` | 0.003 |
| 149 | `SCALE node_6425` | 0.003 |
| 150 | `CPY dist_index_i32` | 0.003 |
| 151 | `GET_ROWS dist_sampled_token` | 0.003 |
| 152 | `FILL node_6429` | 0.008 |
| 153 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 154 | `ADD node_6433` | 0.029 |
| 155 | `TOP_K top_k` | 0.082 |
| 156 | `GET_ROWS top_k_rows` | 0.005 |
| 157 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 158 | `GET_ROWS top_p_candidates` | 0.005 |
| 159 | `GET_ROWS top_p_sorted_logits` | 0.004 |
| 160 | `SOFT_MAX top_p_softmax` | 0.005 |
| 161 | `CUMSUM top_p_cdf` | 0.004 |
| 162 | `SCALE top_p_cdf_scaled` | 0.004 |
| 163 | `STEP top_p_mask` | 0.003 |
| 164 | `SUM top_p_index_f32` | 0.003 |
| 165 | `CLAMP node_6451` | 0.002 |
| 166 | `SCALE top_p_ones` | 0.002 |
| 167 | `CPY _(copy)` | 0.003 |
| 168 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 169 | `LOG top_p_bias` | 0.002 |
| 170 | `ADD top_p_logits` | 0.003 |
| 171 | `SOFT_MAX dist_probs` | 0.003 |
| 172 | `CUMSUM dist_cumsum` | 0.002 |
| 173 | `SUB dist_cumsum` | 0.003 |
| 174 | `STEP dist_mask` | 0.003 |
| 175 | `SUM dist_index_f32` | 0.003 |
| 176 | `CLAMP node_6465` | 0.002 |
| 177 | `SCALE node_6466` | 0.003 |
| 178 | `CPY dist_index_i32` | 0.003 |
| 179 | `GET_ROWS dist_sampled_token` | 0.003 |
| 180 | `FILL node_6470` | 0.008 |
| 181 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 182 | `ADD node_6474` | 0.030 |
| 183 | `TOP_K top_k` | 0.081 |
| 184 | `GET_ROWS top_k_rows` | 0.005 |
| 185 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 186 | `GET_ROWS top_p_candidates` | 0.005 |
| 187 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 188 | `SOFT_MAX top_p_softmax` | 0.004 |
| 189 | `CUMSUM top_p_cdf` | 0.003 |
| 190 | `SCALE top_p_cdf_scaled` | 0.003 |
| 191 | `STEP top_p_mask` | -0.000 |
| 192 | `SUM top_p_index_f32` | 0.000 |
| 193 | `CLAMP node_6492` | 0.000 |
| 194 | `SCALE top_p_ones` | 0.000 |
| 195 | `CPY _(copy)` | -0.000 |
| 196 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 197 | `LOG top_p_bias` | 0.001 |
| 198 | `ADD top_p_logits` | 0.000 |
| 199 | `SOFT_MAX dist_probs` | 0.000 |
| 200 | `CUMSUM dist_cumsum` | -0.000 |
| 201 | `SUB dist_cumsum` | 0.001 |
| 202 | `STEP dist_mask` | 0.000 |
| 203 | `SUM dist_index_f32` | -0.000 |
| 204 | `CLAMP node_6506` | 0.000 |
| 205 | `SCALE node_6507` | 0.000 |
| 206 | `CPY dist_index_i32` | 0.000 |
| 207 | `GET_ROWS dist_sampled_token` | 0.001 |
| 208 | `FILL node_6511` | 0.006 |
| 209 | `SET_ROWS _(reshaped)_(view)` | 0.000 |
| 210 | `ADD node_6515` | 0.027 |
| 211 | `TOP_K top_k` | 0.077 |
| 212 | `GET_ROWS top_k_rows` | 0.003 |
| 213 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 214 | `GET_ROWS top_p_candidates` | 0.002 |
| 215 | `GET_ROWS top_p_sorted_logits` | 0.000 |
| 216 | `SOFT_MAX top_p_softmax` | 0.002 |
| 217 | `CUMSUM top_p_cdf` | 0.001 |
| 218 | `SCALE top_p_cdf_scaled` | 0.000 |
| 219 | `STEP top_p_mask` | -0.000 |
| 220 | `SUM top_p_index_f32` | 0.000 |
| 221 | `CLAMP node_6533` | -0.000 |
| 222 | `SCALE top_p_ones` | 0.000 |
| 223 | `CPY _(copy)` | -0.000 |
| 224 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 225 | `LOG top_p_bias` | -0.000 |
| 226 | `ADD top_p_logits` | 0.000 |
| 227 | `SOFT_MAX dist_probs` | 0.000 |
| 228 | `CUMSUM dist_cumsum` | 0.000 |
| 229 | `SUB dist_cumsum` | 0.001 |
| 230 | `STEP dist_mask` | -0.000 |
| 231 | `SUM dist_index_f32` | -0.000 |
| 232 | `CLAMP node_6547` | -0.000 |
| 233 | `SCALE node_6548` | 0.000 |
| 234 | `CPY dist_index_i32` | -0.000 |
| 235 | `GET_ROWS dist_sampled_token` | 0.001 |
| 236 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (92 passes) |
|---|---:|
| 0 | 10.49 |
| 1 | 9.88 |
| 2 | 9.98 |
| 3 | 10.09 |
| 4 | 7.84 |
| 5 | 9.74 |
| 6 | 8.31 |
| 7 | 9.54 |
| 8 | 7.42 |
| **all** | **83.30** |

