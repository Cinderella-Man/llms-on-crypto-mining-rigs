1255 evaluations on cards 0 to 8: the model's graph 0: 97, 1: 97, 2: 97, 3: 97, 4: 97, 5: 97, 6: 97, 7: 97, 8: 97; the draft's graphs 382 (card 8: 382), its last card 8
main passes per piece (cut at pauses over 3000 ms): 97; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 97 | 0 | 96 | 1: 1, 4: 95 | 92 | 101.64 | 132.41 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 18.96 |
| shared expert | 3.47 |
| hyper-connections (BF16) | 12.30 |
| router | 2.34 |
| attention and recurrent projections | 22.35 |
| Gated DeltaNet state and conv | 8.68 |
| attention (FLASH_ATTN_EXT) | 0.93 |
| other ops without weights | 6.08 |
| other weights | 0.77 |
| **sum** | **75.88** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.54 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.08 |
| output layer | 3.13 |
| other ops without weights | 1.37 |
| other weights | 0.15 |
| **sum** | **7.44** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (92 passes) |
|---|---:|
| routed experts | 19.79 |
| shared expert | 3.64 |
| hyper-connections (BF16) | 12.84 |
| router | 2.44 |
| attention and recurrent projections | 23.17 |
| Gated DeltaNet state and conv | 8.93 |
| attention (FLASH_ATTN_EXT) | 1.02 |
| output layer | 3.13 |
| other ops without weights | 7.45 |
| other weights | 0.92 |
| **sum** | **83.32** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (92 passes) |
|---|---:|
| GATED_DELTA_NET | 8.68 |
| GDN_CONV | 0.73 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 18.96 |
| shared expert, router, hyper-connections | 18.11 |
| everything else | 29.34 |
| **sum** | **75.88** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (92 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.99 |
| the output's hyper-connection products | 0.10 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.03 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.81 |
| everything else | 1.31 |
| **sum** | **7.44** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 92 of 92, 237 launch groups)

| Position | verify-r1 (92 passes) |
|---|---:|
| before the head's product | 3.33 |
| the head's product | 3.13 |
| after the head's product | 0.99 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (92 passes) |
|---|---:|
| GATED_DELTA_NET | 8.68 (35) |
| RANGE_MASK | 0.02 (8) |
| CPY | 0.55 (68) |
| SOFT_MAX | 0.57 (46) |
| MUL | 0.55 (134) |
| SOFTPLUS | 0.11 (35) |
| SCALE | 1.56 (197) |
| REPEAT | 0.01 (2) |
| ARANGE | 0.00 (1) |
| GDN_CONV | 0.73 (35) |
| CONT | 0.50 (39) |
| LIGHTNING_INDEXER | 0.11 (11) |
| SILU | 0.26 (93) |
| GET_ROWS | 0.07 (12) |
| the other 19 ops | 62.15 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (92 passes) |
|---|---:|
| GATED_DELTA_NET | 0.25 (1) |
| RANGE_MASK | 0.00 (1) |
| CPY | 0.05 (15) |
| CUMSUM | 0.02 (8) |
| SOFT_MAX | 0.04 (10) |
| MUL | 0.06 (5) |
| SOFTPLUS | 0.02 (1) |
| SCALE | 0.10 (23) |
| ARGSORT | 0.03 (4) |
| LOG | 0.01 (4) |
| GDN_CONV | 0.03 (1) |
| CONT | 0.02 (4) |
| LIGHTNING_INDEXER | 0.01 (1) |
| SILU | 0.01 (5) |
| the other 19 ops | 6.79 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.002 |
| 120 | `ADD node_6383` | 0.000 |
| 121 | `SCALE result_norm` | 0.001 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.125 |
| 123 | `PAD node_6386` | 0.212 |
| 124 | `FILL node_6388` | 0.011 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.008 |
| 126 | `ADD node_6392` | 0.037 |
| 127 | `TOP_K top_k` | 0.085 |
| 128 | `GET_ROWS top_k_rows` | 0.006 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.010 |
| 130 | `GET_ROWS top_p_candidates` | 0.007 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.005 |
| 132 | `SOFT_MAX top_p_softmax` | 0.005 |
| 133 | `CUMSUM top_p_cdf` | 0.008 |
| 134 | `SCALE top_p_cdf_scaled` | 0.011 |
| 135 | `STEP top_p_mask` | 0.008 |
| 136 | `SUM top_p_index_f32` | 0.011 |
| 137 | `CLAMP node_6410` | 0.007 |
| 138 | `SCALE top_p_ones` | 0.004 |
| 139 | `CPY _(copy)` | 0.006 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.005 |
| 141 | `LOG top_p_bias` | 0.012 |
| 142 | `ADD top_p_logits` | 0.005 |
| 143 | `SOFT_MAX dist_probs` | 0.004 |
| 144 | `CUMSUM dist_cumsum` | 0.003 |
| 145 | `SUB dist_cumsum` | 0.003 |
| 146 | `STEP dist_mask` | 0.002 |
| 147 | `SUM dist_index_f32` | 0.003 |
| 148 | `CLAMP node_6424` | 0.003 |
| 149 | `SCALE node_6425` | 0.004 |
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
| 166 | `SCALE top_p_ones` | 0.003 |
| 167 | `CPY _(copy)` | 0.003 |
| 168 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 169 | `LOG top_p_bias` | 0.003 |
| 170 | `ADD top_p_logits` | 0.003 |
| 171 | `SOFT_MAX dist_probs` | 0.003 |
| 172 | `CUMSUM dist_cumsum` | 0.003 |
| 173 | `SUB dist_cumsum` | 0.003 |
| 174 | `STEP dist_mask` | 0.003 |
| 175 | `SUM dist_index_f32` | 0.003 |
| 176 | `CLAMP node_6465` | 0.003 |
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
| 195 | `CPY _(copy)` | 0.000 |
| 196 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 197 | `LOG top_p_bias` | -0.000 |
| 198 | `ADD top_p_logits` | 0.001 |
| 199 | `SOFT_MAX dist_probs` | 0.000 |
| 200 | `CUMSUM dist_cumsum` | 0.000 |
| 201 | `SUB dist_cumsum` | 0.000 |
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
| 214 | `GET_ROWS top_p_candidates` | 0.003 |
| 215 | `GET_ROWS top_p_sorted_logits` | 0.001 |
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
| 227 | `SOFT_MAX dist_probs` | -0.000 |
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
| 0 | 10.51 |
| 1 | 9.89 |
| 2 | 9.99 |
| 3 | 10.08 |
| 4 | 7.86 |
| 5 | 9.74 |
| 6 | 8.27 |
| 7 | 9.52 |
| 8 | 7.44 |
| **all** | **83.32** |

