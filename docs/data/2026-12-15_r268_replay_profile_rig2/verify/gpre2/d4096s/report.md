998 evaluations on cards 0 to 8: the model's graph 0: 77, 1: 77, 2: 77, 3: 77, 4: 77, 5: 77, 6: 77, 7: 77, 8: 77; the draft's graphs 305 (card 8: 305), its last card 8
main passes per piece (cut at pauses over 3000 ms): 77; passes whose cards are out of order: 0

| request | main passes | prompt passes | generation steps | by draft passes a step | typical steps | median raw GPU time of a typical verify pass, ms | from pass to pass under the profiler, ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| r1 | 77 | 0 | 76 | 4: 76 | 73 | 109.93 | 142.05 |

**GPU time of a pass by part, ms: cards 0 to 7**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 19.17 |
| shared expert | 3.44 |
| hyper-connections (BF16) | 12.41 |
| router | 2.37 |
| attention and recurrent projections | 22.41 |
| Gated DeltaNet state and conv | 8.69 |
| attention (FLASH_ATTN_EXT) | 7.47 |
| other ops without weights | 6.87 |
| other weights | 0.75 |
| **sum** | **83.58** |

**GPU time of a pass by part, ms: card 8**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 0.83 |
| shared expert | 0.17 |
| hyper-connections (BF16) | 0.53 |
| router | 0.10 |
| attention and recurrent projections | 0.83 |
| Gated DeltaNet state and conv | 0.25 |
| attention (FLASH_ATTN_EXT) | 0.66 |
| output layer | 3.13 |
| other ops without weights | 1.45 |
| other weights | 0.15 |
| **sum** | **8.10** |

**GPU time of a pass by part, ms: all cards**

| Part | verify-r1 (73 passes) |
|---|---:|
| routed experts | 20.01 |
| shared expert | 3.61 |
| hyper-connections (BF16) | 12.93 |
| router | 2.47 |
| attention and recurrent projections | 23.24 |
| Gated DeltaNet state and conv | 8.93 |
| attention (FLASH_ATTN_EXT) | 8.13 |
| output layer | 3.13 |
| other ops without weights | 8.32 |
| other weights | 0.90 |
| **sum** | **91.67** |

**Where the difference goes, ms a pass: cards 0 to 7**

| Where | verify-r1 (73 passes) |
|---|---:|
| GATED_DELTA_NET | 8.69 |
| GDN_CONV | 0.74 |
| copies of the PLE conv history (cache_ple_r) | 0.07 |
| routed experts | 19.17 |
| shared expert, router, hyper-connections | 18.22 |
| everything else | 36.69 |
| **sum** | **83.58** |

**Where the difference goes, ms a pass: card 8** (its commonest graph, launch groups in order)

| Where | verify-r1 (73 passes) |
|---|---:|
| the head's product | 3.13 |
| the sampling chain after the product | 0.97 |
| the output's hyper-connection products | 0.11 |
| GATED_DELTA_NET | 0.25 |
| GDN_CONV | 0.02 |
| routed experts | 0.83 |
| shared expert, router, hyper-connections | 0.80 |
| everything else | 1.99 |
| **sum** | **8.10** |

**The last card by position in its graph, ms** (the evaluations with the commonest graph: verify-r1 73 of 73, 237 launch groups)

| Position | verify-r1 (73 passes) |
|---|---:|
| before the head's product | 4.00 |
| the head's product | 3.13 |
| after the head's product | 0.97 |

**By the launch groups' first op, ms a pass (launch groups a pass): cards 0 to 7**

| First op | verify-r1 (73 passes) |
|---|---:|
| GATED_DELTA_NET | 8.69 (35) |
| SWIGLU | -0.00 (2) |
| DSV4_HC_PRE | 0.52 (92) |
| SUM_ROWS | 0.00 (1) |
| FILL | 0.09 (33) |
| RMS_NORM | 0.93 (174) |
| RANGE_MASK | 0.02 (8) |
| SOFTPLUS | 0.10 (35) |
| SQRT | 0.00 (1) |
| REPEAT | 0.01 (2) |
| SOFT_MAX | 0.53 (46) |
| TOP_K_MASK | 0.10 (11) |
| ABS | 0.00 (1) |
| SGN | 0.00 (1) |
| the other 19 ops | 72.58 |

**By the launch groups' first op, ms a pass (launch groups a pass): card 8**

| First op | verify-r1 (73 passes) |
|---|---:|
| GATED_DELTA_NET | 0.25 (1) |
| DSV4_HC_PRE | 0.02 (4) |
| FILL | 0.04 (7) |
| SUB | 0.01 (4) |
| RMS_NORM | 0.06 (10) |
| RANGE_MASK | 0.00 (1) |
| CUMSUM | 0.02 (8) |
| SOFTPLUS | 0.01 (1) |
| SOFT_MAX | 0.04 (10) |
| SUM | 0.01 (8) |
| TOP_K_MASK | 0.01 (1) |
| STEP | 0.01 (8) |
| GDN_CONV | 0.02 (1) |
| SET_ROWS | 0.04 (14) |
| the other 19 ops | 7.56 |

**The last card's launch groups from three before the head's product on, verify-r1, ms**

| Group | Label | ms |
|---|---:|---:|
| 119 | `ADD node_6381` | 0.007 |
| 120 | `ADD node_6383` | 0.006 |
| 121 | `SCALE result_norm` | 0.007 |
| 122 | `MUL_MAT output:q5_K:2560x248320` | 3.128 |
| 123 | `PAD node_6386` | 0.212 |
| 124 | `FILL node_6388` | 0.013 |
| 125 | `SET_ROWS _(reshaped)_(view)` | 0.012 |
| 126 | `ADD node_6392` | 0.045 |
| 127 | `TOP_K top_k` | 0.088 |
| 128 | `GET_ROWS top_k_rows` | 0.012 |
| 129 | `ARGSORT top_p_sorted_idx` | 0.017 |
| 130 | `GET_ROWS top_p_candidates` | 0.009 |
| 131 | `GET_ROWS top_p_sorted_logits` | 0.006 |
| 132 | `SOFT_MAX top_p_softmax` | 0.007 |
| 133 | `CUMSUM top_p_cdf` | 0.005 |
| 134 | `SCALE top_p_cdf_scaled` | 0.008 |
| 135 | `STEP top_p_mask` | 0.004 |
| 136 | `SUM top_p_index_f32` | 0.004 |
| 137 | `CLAMP node_6410` | 0.005 |
| 138 | `SCALE top_p_ones` | 0.004 |
| 139 | `CPY _(copy)` | 0.006 |
| 140 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.003 |
| 141 | `LOG top_p_bias` | 0.002 |
| 142 | `ADD top_p_logits` | 0.003 |
| 143 | `SOFT_MAX dist_probs` | 0.003 |
| 144 | `CUMSUM dist_cumsum` | 0.003 |
| 145 | `SUB dist_cumsum` | 0.003 |
| 146 | `STEP dist_mask` | 0.003 |
| 147 | `SUM dist_index_f32` | 0.003 |
| 148 | `CLAMP node_6424` | 0.003 |
| 149 | `SCALE node_6425` | 0.003 |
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
| 167 | `CPY _(copy)` | 0.003 |
| 168 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.002 |
| 169 | `LOG top_p_bias` | 0.003 |
| 170 | `ADD top_p_logits` | 0.002 |
| 171 | `SOFT_MAX dist_probs` | 0.003 |
| 172 | `CUMSUM dist_cumsum` | 0.002 |
| 173 | `SUB dist_cumsum` | 0.003 |
| 174 | `STEP dist_mask` | 0.002 |
| 175 | `SUM dist_index_f32` | 0.003 |
| 176 | `CLAMP node_6465` | 0.002 |
| 177 | `SCALE node_6466` | 0.003 |
| 178 | `CPY dist_index_i32` | 0.003 |
| 179 | `GET_ROWS dist_sampled_token` | 0.003 |
| 180 | `FILL node_6470` | 0.007 |
| 181 | `SET_ROWS _(reshaped)_(view)` | 0.003 |
| 182 | `ADD node_6474` | 0.029 |
| 183 | `TOP_K top_k` | 0.079 |
| 184 | `GET_ROWS top_k_rows` | 0.005 |
| 185 | `ARGSORT top_p_sorted_idx` | 0.009 |
| 186 | `GET_ROWS top_p_candidates` | 0.005 |
| 187 | `GET_ROWS top_p_sorted_logits` | 0.003 |
| 188 | `SOFT_MAX top_p_softmax` | 0.004 |
| 189 | `CUMSUM top_p_cdf` | 0.003 |
| 190 | `SCALE top_p_cdf_scaled` | 0.003 |
| 191 | `STEP top_p_mask` | 0.000 |
| 192 | `SUM top_p_index_f32` | 0.000 |
| 193 | `CLAMP node_6492` | 0.000 |
| 194 | `SCALE top_p_ones` | 0.000 |
| 195 | `CPY _(copy)` | -0.000 |
| 196 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 197 | `LOG top_p_bias` | -0.000 |
| 198 | `ADD top_p_logits` | 0.001 |
| 199 | `SOFT_MAX dist_probs` | 0.000 |
| 200 | `CUMSUM dist_cumsum` | -0.000 |
| 201 | `SUB dist_cumsum` | 0.000 |
| 202 | `STEP dist_mask` | 0.000 |
| 203 | `SUM dist_index_f32` | -0.000 |
| 204 | `CLAMP node_6506` | 0.000 |
| 205 | `SCALE node_6507` | -0.000 |
| 206 | `CPY dist_index_i32` | 0.000 |
| 207 | `GET_ROWS dist_sampled_token` | 0.001 |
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
| 218 | `SCALE top_p_cdf_scaled` | 0.000 |
| 219 | `STEP top_p_mask` | -0.000 |
| 220 | `SUM top_p_index_f32` | 0.000 |
| 221 | `CLAMP node_6533` | 0.000 |
| 222 | `SCALE top_p_ones` | 0.000 |
| 223 | `CPY _(copy)` | -0.000 |
| 224 | `SET_ROWS top_p_mask_(reshaped)_(view)` | 0.000 |
| 225 | `LOG top_p_bias` | 0.000 |
| 226 | `ADD top_p_logits` | 0.000 |
| 227 | `SOFT_MAX dist_probs` | -0.000 |
| 228 | `CUMSUM dist_cumsum` | -0.000 |
| 229 | `SUB dist_cumsum` | 0.001 |
| 230 | `STEP dist_mask` | -0.000 |
| 231 | `SUM dist_index_f32` | 0.000 |
| 232 | `CLAMP node_6547` | -0.000 |
| 233 | `SCALE node_6548` | 0.000 |
| 234 | `CPY dist_index_i32` | -0.000 |
| 235 | `GET_ROWS dist_sampled_token` | 0.001 |
| 236 | `SET_ROWS h_nextn_dev_(view)` | 0.007 |

**Per card, ms a pass (the profiler's cost subtracted per span)**

| Card | verify-r1 (73 passes) |
|---|---:|
| 0 | 11.12 |
| 1 | 11.25 |
| 2 | 10.76 |
| 3 | 11.44 |
| 4 | 8.57 |
| 5 | 10.48 |
| 6 | 9.77 |
| 7 | 10.19 |
| 8 | 8.10 |
| **all** | **91.67** |

