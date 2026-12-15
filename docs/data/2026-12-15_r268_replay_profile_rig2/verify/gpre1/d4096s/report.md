998 evaluations on cards 0 to 8: the model's graph 0: 77, 1: 77, 2: 77, 3: 77, 4: 77, 5: 77, 6: 77, 7: 77, 8: 77; the draft's graphs 305 (card 8: 305), its last card 8
main passes per piece (cut at pauses over 3000 ms): 77; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 77 | 0 | 76 | 4: 76 | 73 | 109.87 | 141.15 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 19.16 |
| shared expert | 3.45 |
| hyper-connections (BF16) | 12.38 |
| router | 2.35 |
| attention and recurrent projections | 22.42 |
| Gated DeltaNet state and conv | 8.69 |
| attention (FLASH_ATTN_EXT) | 7.46 |
| other ops without weights | 6.81 |
| other weights | 0.76 |
| **sum** | **83.47** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 0.84 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.66 |
| output layer | 3.13 |
| other ops without weights | 1.43 |
| other weights | 0.15 |
| **sum** | **8.08** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 20.00 |
| shared expert | 3.62 |
| hyper-connections (BF16) | 12.91 |
| router | 2.45 |
| attention and recurrent projections | 23.24 |
| Gated DeltaNet state and conv | 8.94 |
| attention (FLASH_ATTN_EXT) | 8.12 |
| output layer | 3.13 |
| other ops without weights | 8.24 |
| other weights | 0.91 |
| **sum** | **91.55** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (73 passes) |
|---|---:|
| GATED_DELTA_NET | 8.69 |
| GDN_CONV | 0.73 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.16 |
| shared expert, router, hyper-connections | 18.18 |
| everything else | 36.64 |
| **sum** | **83.47** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (73 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.97 |
| the output's hyper-connection products | 0.10 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.84 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.97 |
| **sum** | **8.08** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 73 of 73, 237 launch groups)

| Position | verify-r1 (73 passes) |
|---|---:|
| before the head's product | 3.98 |
| the head's product | 3.13 |
| after the head's product | 0.97 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (73 passes) |
|---|---:|
| SCALE | 1.53 (197) |
| SOFTPLUS | 0.11 (35) |
| RANGE_MASK | 0.02 (8) |
| CONCAT | 0.14 (12) |
| SGN | 0.00 (1) |
| SILU | 0.22 (93) |
| FILL | 0.09 (33) |
| FLASH_ATTN_EXT | 7.46 (11) |
| SUM_ROWS | 0.00 (1) |
| MUL_MAT | 39.57 (699) |
| SOFT_MAX | 0.53 (46) |
| ROPE | 0.12 (44) |
| ARANGE | 0.00 (1) |
| TOP_K | 0.50 (11) |
| the other 19 ops | 33.16 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (73 passes) |
|---|---:|
| SCALE | 0.09 (23) |
| SOFTPLUS | 0.01 (1) |
| RANGE_MASK | 0.00 (1) |
| CONCAT | 0.00 (1) |
| SILU | 0.00 (5) |
| FILL | 0.04 (7) |
| FLASH_ATTN_EXT | 0.66 (1) |
| MUL_MAT | 4.83 (34) |
| SOFT_MAX | 0.04 (10) |
| ROPE | 0.01 (4) |
| TOP_K | 0.37 (5) |
| PAD | 0.22 (1) |
| SIGMOID | 0.01 (5) |
| SUM | 0.02 (8) |
| the other 19 ops | 1.77 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.000 |
| 120 | `ADD node_6383` | 0.000 |
| 121 | `SCALE result_norm` | 0.005 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.131 |
| 123 | `PAD node_6386` | 0.215 |
| 124 | `FILL node_6388` | 0.013 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.010 |
| 126 | `ADD node_6392` | 0.040 |
| 127 | `TOP_K top_k` | 0.091 |
| 128 | `GET_ROWS top_k_rows` | 0.009 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.011 |
| 130 | `GET_ROWS top_p_candidates` | 0.008 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.011 |
| 132 | `SOFT_MAX top_p_softmax` | 0.008 |
| 133 | `CUMSUM top_p_cdf` | 0.009 |
| 134 | `SCALE top_p_cdf_scaled` | 0.003 |
| 135 | `STEP top_p_mask` | 0.010 |
| 136 | `SUM top_p_index_f32` | 0.007 |
| 137 | `CLAMP node_6410` | 0.002 |
| 138 | `SCALE top_p_ones` | 0.005 |
| 139 | `CPY _(copy)` | 0.003 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.004 |
| 142 | `ADD top_p_logits` | 0.007 |
| 143 | `SOFT_MAX dist_probs` | 0.003 |
| 144 | `CUMSUM dist_cumsum` | 0.003 |
| 145 | `SUB dist_cumsum` | 0.003 |
| 146 | `STEP dist_mask` | 0.003 |
| 147 | `SUM dist_index_f32` | 0.004 |
| 148 | `CLAMP node_6424` | 0.004 |
| 149 | `SCALE node_6425` | 0.002 |
| 150 | `CPY dist_index_i32` | 0.003 |
| 151 | `GET_ROWS dist_sampled_token` | 0.003 |
| 152 | `FILL node_6429` | 0.008 |
| 153 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 154 | `ADD node_6433` | 0.029 |
| 155 | `TOP_K top_k` | 0.080 |
| 156 | `GET_ROWS top_k_rows` | 0.005 |
| 157 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 158 | `GET_ROWS top_p_candidates` | 0.005 |
| 159 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 160 | `SOFT_MAX top_p_softmax` | 0.004 |
| 161 | `CUMSUM top_p_cdf` | 0.003 |
| 162 | `SCALE top_p_cdf_scaled` | 0.003 |
| 163 | `STEP top_p_mask` | 0.003 |
| 164 | `SUM top_p_index_f32` | 0.003 |
| 165 | `CLAMP node_6451` | 0.003 |
| 166 | `SCALE top_p_ones` | 0.002 |
| 167 | `CPY _(copy)` | 0.002 |
| 168 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 169 | `LOG top_p_bias` | 0.003 |
| 170 | `ADD top_p_logits` | 0.002 |
| 171 | `SOFT_MAX dist_probs` | 0.003 |
| 172 | `CUMSUM dist_cumsum` | 0.002 |
| 173 | `SUB dist_cumsum` | 0.003 |
| 174 | `STEP dist_mask` | 0.002 |
| 175 | `SUM dist_index_f32` | 0.003 |
| 176 | `CLAMP node_6465` | 0.003 |
| 177 | `SCALE node_6466` | 0.003 |
| 178 | `CPY dist_index_i32` | 0.003 |
| 179 | `GET_ROWS dist_sampled_token` | 0.003 |
| 180 | `FILL node_6470` | 0.007 |
| 181 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 182 | `ADD node_6474` | 0.029 |
| 183 | `TOP_K top_k` | 0.080 |
| 184 | `GET_ROWS top_k_rows` | 0.005 |
| 185 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 186 | `GET_ROWS top_p_candidates` | 0.005 |
| 187 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 188 | `SOFT_MAX top_p_softmax` | 0.004 |
| 189 | `CUMSUM top_p_cdf` | 0.003 |
| 190 | `SCALE top_p_cdf_scaled` | 0.003 |
| 191 | `STEP top_p_mask` | -0.000 |
| 192 | `SUM top_p_index_f32` | 0.000 |
| 193 | `CLAMP node_6492` | -0.000 |
| 194 | `SCALE top_p_ones` | 0.000 |
| 195 | `CPY _(copy)` | -0.000 |
| 196 | `SET_ROWS top_p_mask_(reshaped)_(view)` | -0.000 |
| 197 | `LOG top_p_bias` | -0.000 |
| 198 | `ADD top_p_logits` | 0.000 |
| 199 | `SOFT_MAX dist_probs` | 0.000 |
| 200 | `CUMSUM dist_cumsum` | -0.000 |
| 201 | `SUB dist_cumsum` | 0.000 |
| 202 | `STEP dist_mask` | 0.000 |
| 203 | `SUM dist_index_f32` | -0.000 |
| 204 | `CLAMP node_6506` | 0.000 |
| 205 | `SCALE node_6507` | -0.000 |
| 206 | `CPY dist_index_i32` | 0.000 |
| 207 | `GET_ROWS dist_sampled_token` | 0.000 |
| 208 | `FILL node_6511` | 0.005 |
| 209 | `SET_ROWS _(reshaped)_(view)` | 0.000 |
| 210 | `ADD node_6515` | 0.027 |
| 211 | `TOP_K top_k` | 0.077 |
| 212 | `GET_ROWS top_k_rows` | 0.003 |
| 213 | `ARGSORT top_p_sorted_idx` | 0.006 |
| 214 | `GET_ROWS top_p_candidates` | 0.002 |
| 215 | `GET_ROWS top_p_sorted_logits` | 0.001 |
| 216 | `SOFT_MAX top_p_softmax` | 0.002 |
| 217 | `CUMSUM top_p_cdf` | 0.001 |
| 218 | `SCALE top_p_cdf_scaled` | -0.000 |
| 219 | `STEP top_p_mask` | -0.000 |
| 220 | `SUM top_p_index_f32` | 0.000 |
| 221 | `CLAMP node_6533` | 0.000 |
| 222 | `SCALE top_p_ones` | 0.000 |
| 223 | `CPY _(copy)` | -0.000 |
| 224 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 225 | `LOG top_p_bias` | -0.000 |
| 226 | `ADD top_p_logits` | 0.000 |
| 227 | `SOFT_MAX dist_probs` | -0.000 |
| 228 | `CUMSUM dist_cumsum` | -0.000 |
| 229 | `SUB dist_cumsum` | 0.000 |
| 230 | `STEP dist_mask` | -0.000 |
| 231 | `SUM dist_index_f32` | -0.000 |
| 232 | `CLAMP node_6547` | -0.000 |
| 233 | `SCALE node_6548` | 0.000 |
| 234 | `CPY dist_index_i32` | -0.000 |
| 235 | `GET_ROWS dist_sampled_token` | 0.000 |
| 236 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (73 passes) |
|---|---:|
| 0 | 11.12 |
| 1 | 11.25 |
| 2 | 10.76 |
| 3 | 11.44 |
| 4 | 8.57 |
| 5 | 10.49 |
| 6 | 9.62 |
| 7 | 10.22 |
| 8 | 8.08 |
| **all** | **91.55** |

