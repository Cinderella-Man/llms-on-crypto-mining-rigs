## 1. The replies

| Request | Loads | Different replies | Token ids (md5) by loads | Drafted / accepted |
|---|---:|---:|---:|---:|
| d0p1 | 12 | 1 | `2aadc9cf` 12 loads | 321 / 147 |
| d0p2 | 12 | 1 | `2aadc9cf` 12 loads | 318 / 148 |
| d0s | 12 | 1 | `1f333fb2` 12 loads | 285 / 159 |
| d4096p1 | 12 | 1 | `a6fe689c` 12 loads | 264 / 166 |
| d4096p2 | 12 | 1 | `a6fe689c` 12 loads | 264 / 166 |
| d4096s | 12 | 1 | `34cfdc79` 12 loads | 228 / 179 |

## 2. The step without a profiler, ms (the server's generation time over its steps)

| Request | pre1, pre2 | rsr1, rsr2 | rsr − pre | spread | class | hpre1, hpre2 (host profile) | hrsr1, hrsr2 | hrsr − hpre | spread | class |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| d0p1 | 103.39, 103.36 | 103.66, 103.53 | +0.22 | 0.13 | loss | 104.10, 103.87 | 103.82, 103.42 | -0.37 | 0.41 | negligible |
| d0p2 | 98.70, 98.65 | 98.89, 98.82 | +0.18 | 0.07 | loss | 99.15, 99.20 | 99.29, 99.29 | +0.12 | 0.05 | loss |
| d0s | 101.55, 107.17 | 101.65, 101.37 | -2.84 | 5.62 | negligible | 102.68, 101.92 | 102.37, 101.41 | -0.41 | 0.96 | negligible |
| d4096p1 | 115.69, 126.96 | 116.60, 116.77 | -4.64 | 11.26 | negligible | 118.05, 116.77 | 117.24, 117.12 | -0.23 | 1.29 | negligible |
| d4096p2 | 107.68, 108.91 | 109.02, 109.50 | +0.97 | 1.23 | negligible | 109.95, 111.38 | 109.24, 109.49 | -1.29 | 1.43 | negligible |
| d4096s | 110.33, 121.21 | 110.71, 110.83 | -5.00 | 10.88 | negligible | 110.36, 110.80 | 110.91, 111.03 | +0.39 | 0.44 | negligible |

## 3. The step split (host profile), ms, the mean over each request's generation steps from step 3 on

**d0p1**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 103.95, 103.85 | 103.72, 103.27 | -0.41 | 0.45 | negligible |
| verify pass: span | 88.68, 88.85 | 88.92, 88.97 | +0.18 | 0.17 | loss |
| verify pass: GPU time, nine cards | 85.14, 85.29 | 85.38, 85.43 | +0.19 | 0.15 | loss |
| verify pass: the rest of its span | 3.54, 3.56 | 3.54, 3.54 | -0.01 | 0.02 | negligible |
| the draft's part (step − verify span) | 15.27, 15.00 | 14.80, 14.29 | -0.59 | 0.50 | gain |
| steps | 105, 105 | 105, 105 |  |  |  |

**d0p2**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 100.03, 100.08 | 100.09, 100.10 | +0.05 | 0.05 | negligible |
| verify pass: span | 87.54, 87.53 | 87.57, 87.60 | +0.05 | 0.03 | loss |
| verify pass: GPU time, nine cards | 84.01, 84.02 | 84.06, 84.08 | +0.05 | 0.02 | loss |
| verify pass: the rest of its span | 3.53, 3.51 | 3.51, 3.52 | -0.00 | 0.02 | negligible |
| the draft's part (step − verify span) | 12.49, 12.55 | 12.52, 12.51 | -0.01 | 0.06 | negligible |
| steps | 104, 104 | 104, 104 |  |  |  |

**d0s**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 103.47, 102.85 | 103.17, 102.22 | -0.47 | 0.94 | negligible |
| verify pass: span | 87.66, 87.55 | 87.80, 87.77 | +0.18 | 0.10 | loss |
| verify pass: GPU time, nine cards | 84.11, 84.01 | 84.26, 84.22 | +0.18 | 0.10 | loss |
| verify pass: the rest of its span | 3.55, 3.55 | 3.55, 3.55 | -0.00 | 0.00 | negligible |
| the draft's part (step − verify span) | 15.82, 15.30 | 15.36, 14.45 | -0.65 | 0.91 | negligible |
| steps | 93, 93 | 93, 93 |  |  |  |

**d4096p1**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 116.52, 115.15 | 115.45, 115.31 | -0.45 | 1.36 | negligible |
| verify pass: span | 97.32, 97.37 | 97.52, 97.56 | +0.20 | 0.05 | loss |
| verify pass: GPU time, nine cards | 93.71, 93.77 | 93.92, 93.96 | +0.20 | 0.06 | loss |
| verify pass: the rest of its span | 3.61, 3.60 | 3.60, 3.60 | -0.00 | 0.01 | negligible |
| the draft's part (step − verify span) | 19.20, 17.79 | 17.92, 17.75 | -0.65 | 1.41 | negligible |
| steps | 84, 84 | 84, 84 |  |  |  |

**d4096p2**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 110.90, 112.36 | 110.17, 110.42 | -1.33 | 1.46 | negligible |
| verify pass: span | 96.02, 95.98 | 96.03, 96.20 | +0.11 | 0.17 | negligible |
| verify pass: GPU time, nine cards | 92.46, 92.42 | 92.46, 92.63 | +0.11 | 0.16 | negligible |
| verify pass: the rest of its span | 3.55, 3.56 | 3.56, 3.57 | +0.01 | 0.01 | loss |
| the draft's part (step − verify span) | 14.88, 16.38 | 14.15, 14.22 | -1.45 | 1.50 | negligible |
| steps | 86, 86 | 86, 86 |  |  |  |

**d4096s**

| Part | hpre1, hpre2 | hrsr1, hrsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| step | 111.17, 111.73 | 111.77, 111.87 | +0.38 | 0.56 | negligible |
| verify pass: span | 95.87, 95.89 | 96.11, 96.16 | +0.26 | 0.05 | loss |
| verify pass: GPU time, nine cards | 92.29, 92.27 | 92.52, 92.58 | +0.27 | 0.06 | loss |
| verify pass: the rest of its span | 3.58, 3.62 | 3.59, 3.58 | -0.02 | 0.04 | negligible |
| the draft's part (step − verify span) | 15.30, 15.83 | 15.67, 15.71 | +0.12 | 0.53 | negligible |
| steps | 73, 73 | 73, 73 |  |  |  |

## 4. The verify pass by where its GPU time goes (group profile, typical passes), ms a pass, every card

**d0p1**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.13, 3.13 | 3.12, 3.12 | -0.01 | 0.00 | gain |
| the sampling chain after the product | 0.88, 0.88 | 0.84, 0.84 | -0.04 | 0.00 | gain |
| the output's hyper-connection products | 0.11, 0.10 | 0.11, 0.11 | +0.00 | 0.00 | loss |
| GATED_DELTA_NET | 8.89, 8.89 | 5.77, 5.76 | -3.13 | 0.01 | gain |
| GDN_CONV | 0.75, 0.77 | 0.00, 0.00 | -0.76 | 0.01 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 19.98, 19.98 | 19.96, 19.95 | -0.03 | 0.01 | gain |
| shared expert, router, hyper-connections | 18.91, 18.86 | 18.76, 18.75 | -0.13 | 0.04 | gain |
| everything else | 30.38, 30.34 | 34.20, 34.20 | +3.84 | 0.05 | loss |
| the pass | 83.10, 83.02 | 82.76, 82.73 | -0.31 | 0.09 | gain |
| typical passes | 104, 104 | 104, 104 |  |  |  |

**d0p2**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.13, 3.14 | 3.12, 3.12 | -0.01 | 0.00 | gain |
| the sampling chain after the product | 0.86, 0.87 | 0.82, 0.84 | -0.03 | 0.02 | gain |
| the output's hyper-connection products | 0.11, 0.11 | 0.11, 0.11 | -0.00 | 0.00 | gain |
| GATED_DELTA_NET | 8.91, 8.91 | 5.78, 5.78 | -3.13 | 0.00 | gain |
| GDN_CONV | 0.76, 0.75 | 0.00, 0.00 | -0.75 | 0.01 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 19.99, 20.00 | 19.99, 19.98 | -0.01 | 0.01 | negligible |
| shared expert, router, hyper-connections | 18.88, 18.93 | 18.76, 18.80 | -0.12 | 0.04 | gain |
| everything else | 30.49, 30.43 | 34.32, 34.30 | +3.85 | 0.06 | loss |
| the pass | 83.21, 83.19 | 82.92, 82.93 | -0.27 | 0.01 | gain |
| typical passes | 103, 103 | 103, 103 |  |  |  |

**d0s**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.13, 3.12 | 3.12, 3.12 | -0.01 | 0.00 | gain |
| the sampling chain after the product | 0.96, 0.99 | 0.92, 0.90 | -0.07 | 0.03 | gain |
| the output's hyper-connection products | 0.11, 0.10 | 0.11, 0.11 | +0.00 | 0.00 | negligible |
| GATED_DELTA_NET | 8.92, 8.93 | 5.88, 5.88 | -3.05 | 0.00 | gain |
| GDN_CONV | 0.75, 0.75 | 0.00, 0.00 | -0.75 | 0.01 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 19.77, 19.79 | 19.76, 19.76 | -0.02 | 0.01 | gain |
| shared expert, router, hyper-connections | 18.95, 18.92 | 18.77, 18.79 | -0.16 | 0.03 | gain |
| everything else | 30.64, 30.65 | 34.46, 34.45 | +3.81 | 0.01 | loss |
| the pass | 83.30, 83.32 | 83.01, 83.01 | -0.30 | 0.02 | gain |
| typical passes | 92, 92 | 92, 92 |  |  |  |

**d4096p1**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.13, 3.13 | 3.12, 3.13 | -0.00 | 0.01 | negligible |
| the sampling chain after the product | 0.86, 0.88 | 0.81, 0.82 | -0.05 | 0.02 | gain |
| the output's hyper-connection products | 0.11, 0.10 | 0.11, 0.11 | +0.00 | 0.01 | negligible |
| GATED_DELTA_NET | 8.93, 8.93 | 5.93, 5.93 | -3.00 | 0.00 | gain |
| GDN_CONV | 0.78, 0.78 | 0.00, 0.00 | -0.78 | 0.00 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 20.29, 20.29 | 20.27, 20.28 | -0.02 | 0.01 | gain |
| shared expert, router, hyper-connections | 18.92, 18.90 | 18.76, 18.76 | -0.15 | 0.02 | gain |
| everything else | 38.55, 38.59 | 42.39, 42.38 | +3.82 | 0.03 | loss |
| the pass | 91.63, 91.66 | 91.41, 91.41 | -0.24 | 0.04 | gain |
| typical passes | 84, 84 | 84, 84 |  |  |  |

**d4096p2**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.14, 3.13 | 3.12, 3.12 | -0.01 | 0.01 | negligible |
| the sampling chain after the product | 0.87, 0.89 | 0.82, 0.82 | -0.06 | 0.03 | gain |
| the output's hyper-connection products | 0.11, 0.10 | 0.11, 0.11 | +0.00 | 0.00 | loss |
| GATED_DELTA_NET | 8.94, 8.93 | 5.94, 5.94 | -2.99 | 0.01 | gain |
| GDN_CONV | 0.75, 0.76 | 0.00, 0.00 | -0.75 | 0.01 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 20.30, 20.34 | 20.30, 20.32 | -0.01 | 0.03 | negligible |
| shared expert, router, hyper-connections | 18.92, 18.91 | 18.77, 18.77 | -0.14 | 0.01 | gain |
| everything else | 38.58, 38.58 | 42.39, 42.38 | +3.81 | 0.01 | loss |
| the pass | 91.66, 91.70 | 91.46, 91.46 | -0.22 | 0.04 | gain |
| typical passes | 84, 84 | 84, 84 |  |  |  |

**d4096s**

| Where | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| the head's product | 3.13, 3.13 | 3.12, 3.12 | -0.01 | 0.00 | gain |
| the sampling chain after the product | 0.97, 0.97 | 0.89, 0.91 | -0.07 | 0.01 | gain |
| the output's hyper-connection products | 0.10, 0.10 | 0.11, 0.11 | +0.00 | 0.01 | negligible |
| GATED_DELTA_NET | 8.94, 8.93 | 6.08, 6.08 | -2.86 | 0.01 | gain |
| GDN_CONV | 0.75, 0.75 | 0.00, 0.00 | -0.75 | 0.00 | gain |
| copies of the PLE conv history (cache_ple_r) | 0.07, 0.07 | 0.01, 0.01 | -0.06 | 0.00 | gain |
| routed experts | 20.00, 20.01 | 20.00, 20.00 | -0.00 | 0.01 | negligible |
| shared expert, router, hyper-connections | 18.98, 19.01 | 18.76, 18.75 | -0.24 | 0.03 | gain |
| everything else | 38.62, 38.69 | 42.55, 42.47 | +3.86 | 0.08 | loss |
| the pass | 91.55, 91.67 | 91.52, 91.45 | -0.13 | 0.12 | gain |
| typical passes | 73, 73 | 73, 73 |  |  |  |

## 5. Launch groups whose time differs, ms a pass (group profile, typical passes, every card; mean of the two loads of each arm; groups a pass in parentheses)

**d0p1** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.891 (36) | – | -8.891 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 5.762 (36) | +5.762 |
| `GET_ROWS node` | 0.099 (22) | 2.081 (203) | +1.983 |
| `CONCAT node` | 0.140 (13) | 0.914 (49) | +0.774 |
| `CONT conv_input` | – | 0.770 (37) | +0.770 |
| `GDN_CONV+CPY gdn_conv` | 0.761 (36) | – | -0.761 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.199 (36) | +0.199 |
| `RMS_NORM+SCALE node` | – | 0.157 (72) | +0.157 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.335 (36) | 0.225 (36) | -0.110 |
| `ADD node` | 0.415 (84) | 0.307 (84) | -0.108 |
| `CPY hop_wide` | 0.299 (8) | 0.197 (8) | -0.103 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.591 (18) | 4.680 (18) | +0.090 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.088 (4) | +0.088 |
| `CONT node_(view)_(transposed)_(cont)` | 0.088 (4) | – | -0.088 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `MUL gate` | 0.148 (36) | 0.088 (36) | -0.060 |
| `SILU node` | 0.240 (98) | 0.189 (98) | -0.051 |
| `DSV4_HC_PRE hc_mixed` | 0.555 (96) | 0.507 (96) | -0.048 |
| `RMS_NORM+MUL norm` | 0.125 (48) | 0.169 (48) | +0.045 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.521 (48) | 2.476 (48) | -0.044 |
| `SOFTPLUS a_softplus` | 0.117 (36) | 0.076 (36) | -0.041 |
| `SCALE+SIGMOID+SCALE+DSV4_HC_POST hc_inject` | 1.281 (96) | 1.320 (96) | +0.039 |
| `SCALE node` | 0.316 (111) | 0.282 (110) | -0.035 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.837 (13) | 1.870 (13) | +0.033 |
| `SET_ROWS kpool_dev_idxs` | 0.037 (9) | 0.069 (9) | +0.031 |
| `MUL_MAT hc_attn_inject:bf16:10240x4` | 0.383 (48) | 0.412 (48) | +0.028 |
| `MUL_MAT hc_attn_up:bf16:320x10240` | 2.596 (48) | 2.568 (48) | -0.028 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.600 (48) | 2.575 (48) | -0.025 |
| `MUL_MAT ssm_beta:bf16:2560x48` | 0.173 (36) | 0.150 (36) | -0.023 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.019 (1) | +0.019 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.014 (1) | +0.014 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.012 (1) | +0.012 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.009 (1) | +0.009 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l6_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| **every launch group** | **83.06** | **82.75** | **-0.31** |

**d0p2** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.908 (36) | – | -8.908 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 5.781 (36) | +5.781 |
| `GET_ROWS node` | 0.104 (22) | 2.091 (203) | +1.987 |
| `CONT conv_input` | – | 0.774 (37) | +0.774 |
| `GDN_CONV+CPY gdn_conv` | 0.753 (36) | – | -0.753 |
| `CONCAT node` | 0.137 (13) | 0.877 (49) | +0.740 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.203 (36) | +0.203 |
| `RMS_NORM+SCALE node` | – | 0.160 (72) | +0.160 |
| `CPY hop_wide` | 0.314 (8) | 0.195 (8) | -0.118 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.325 (36) | 0.228 (36) | -0.098 |
| `ADD node` | 0.408 (84) | 0.313 (84) | -0.094 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.613 (18) | 4.705 (18) | +0.092 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.088 (4) | +0.088 |
| `CONT node_(view)_(transposed)_(cont)` | 0.088 (4) | – | -0.088 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `SOFTPLUS a_softplus` | 0.130 (36) | 0.075 (36) | -0.055 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.841 (13) | 1.894 (13) | +0.053 |
| `MUL gate` | 0.133 (36) | 0.086 (36) | -0.047 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.528 (48) | 2.483 (48) | -0.045 |
| `SILU node` | 0.231 (98) | 0.191 (98) | -0.040 |
| `RMS_NORM+MUL node` | 0.649 (100) | 0.610 (100) | -0.039 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.604 (48) | 2.569 (48) | -0.035 |
| `MUL_MAT hc_attn_up:bf16:320x10240` | 2.606 (48) | 2.572 (48) | -0.034 |
| `SCALE node` | 0.311 (111) | 0.279 (110) | -0.033 |
| `MUL_MAT hc_attn_inject:bf16:10240x4` | 0.380 (48) | 0.407 (48) | +0.027 |
| `RMS_NORM+MUL norm` | 0.132 (48) | 0.155 (48) | +0.023 |
| `ROPE Qcur` | 0.048 (12) | 0.069 (12) | +0.022 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.018 (1) | +0.018 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.017 (1) | +0.017 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.017 (1) | +0.017 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.011 (1) | +0.011 |
| `CPY cache_r_l12_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l6_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l8_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| `CPY cache_r_l32_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| **every launch group** | **83.20** | **82.93** | **-0.27** |

**d0s** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.926 (36) | – | -8.926 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 5.877 (36) | +5.877 |
| `GET_ROWS node` | 0.082 (14) | 2.088 (195) | +2.006 |
| `CONCAT node` | 0.148 (13) | 0.964 (49) | +0.817 |
| `CONT conv_input` | – | 0.787 (37) | +0.787 |
| `GDN_CONV+CPY gdn_conv` | 0.749 (36) | – | -0.749 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.200 (36) | +0.200 |
| `RMS_NORM+SCALE node` | – | 0.179 (72) | +0.179 |
| `CPY hop_wide` | 0.299 (8) | 0.194 (8) | -0.106 |
| `CONT node_(view)_(transposed)_(cont)` | 0.090 (4) | – | -0.090 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.088 (4) | +0.088 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.317 (36) | 0.235 (36) | -0.081 |
| `SILU node` | 0.264 (98) | 0.185 (98) | -0.079 |
| `MUL gate` | 0.160 (36) | 0.090 (36) | -0.070 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `ADD node` | 0.401 (84) | 0.337 (84) | -0.064 |
| `SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV ffn_moe_probs` | 0.583 (48) | 0.528 (48) | -0.055 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.624 (18) | 4.677 (18) | +0.052 |
| `SCALE node` | 0.333 (115) | 0.286 (114) | -0.048 |
| `DSV4_HC_PRE hc_mixed` | 0.539 (96) | 0.494 (96) | -0.045 |
| `SOFTPLUS a_softplus` | 0.122 (36) | 0.080 (36) | -0.041 |
| `MUL_MAT ffn_gate_inp:f32:2560x512` | 2.447 (48) | 2.412 (48) | -0.035 |
| `RMS_NORM+MUL node` | 0.624 (100) | 0.590 (100) | -0.034 |
| `MUL_MAT hc_attn_inject:bf16:10240x4` | 0.377 (48) | 0.410 (48) | +0.034 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.848 (13) | 1.880 (13) | +0.032 |
| `FILL node` | 0.123 (40) | 0.155 (40) | +0.032 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.514 (48) | 2.483 (48) | -0.031 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.603 (48) | 2.574 (48) | -0.029 |
| `MUL_MAT hc_attn_up:bf16:320x10240` | 2.594 (48) | 2.568 (48) | -0.026 |
| `RMS_NORM+MUL norm` | 0.136 (48) | 0.156 (48) | +0.021 |
| `MUL_MAT ssm_beta:bf16:2560x48` | 0.188 (36) | 0.167 (36) | -0.020 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.018 (1) | +0.018 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.015 (1) | +0.015 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.009 (1) | +0.009 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.008 (1) | +0.008 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l9_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l32_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| **every launch group** | **83.31** | **83.01** | **-0.30** |

**d4096p1** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.929 (36) | – | -8.929 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 5.932 (36) | +5.932 |
| `GET_ROWS node` | 0.093 (22) | 2.062 (203) | +1.968 |
| `CONCAT node` | 0.146 (13) | 0.965 (49) | +0.819 |
| `CONT conv_input` | – | 0.785 (37) | +0.785 |
| `GDN_CONV+CPY gdn_conv` | 0.776 (36) | – | -0.776 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.194 (36) | +0.194 |
| `RMS_NORM+SCALE node` | – | 0.159 (72) | +0.159 |
| `ADD node` | 0.453 (84) | 0.312 (84) | -0.142 |
| `CPY hop_wide` | 0.311 (8) | 0.191 (8) | -0.120 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.350 (36) | 0.231 (36) | -0.118 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.089 (4) | +0.089 |
| `CONT node_(view)_(transposed)_(cont)` | 0.088 (4) | – | -0.088 |
| `SCALE node` | 0.348 (111) | 0.273 (110) | -0.075 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.635 (18) | 4.697 (18) | +0.063 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.839 (13) | 1.901 (13) | +0.063 |
| `DSV4_HC_PRE hc_mixed` | 0.555 (96) | 0.500 (96) | -0.055 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.521 (48) | 2.471 (48) | -0.050 |
| `MUL gate` | 0.142 (36) | 0.094 (36) | -0.048 |
| `SILU node` | 0.231 (98) | 0.184 (98) | -0.046 |
| `SOFTPLUS a_softplus` | 0.121 (36) | 0.079 (36) | -0.042 |
| `MUL_MAT ssm_out:q5_K:6144x2560` | 0.525 (3) | 0.562 (3) | +0.037 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.613 (48) | 2.576 (48) | -0.037 |
| `RMS_NORM+MUL norm` | 0.146 (48) | 0.176 (48) | +0.030 |
| `SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV ffn_moe_probs` | 0.556 (48) | 0.526 (48) | -0.030 |
| `MUL_MAT ffn_gate_inp:f32:2560x512` | 2.442 (48) | 2.421 (48) | -0.021 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.010 (1) | +0.010 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.009 (1) | +0.009 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l6_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| `CPY cache_r_l32_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| **every launch group** | **91.65** | **91.41** | **-0.24** |

**d4096p2** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.931 (36) | – | -8.931 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 5.940 (36) | +5.940 |
| `GET_ROWS node` | 0.097 (22) | 2.069 (203) | +1.972 |
| `CONCAT node` | 0.141 (13) | 0.962 (49) | +0.821 |
| `CONT conv_input` | – | 0.783 (37) | +0.783 |
| `GDN_CONV+CPY gdn_conv` | 0.753 (36) | – | -0.753 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.197 (36) | +0.197 |
| `RMS_NORM+SCALE node` | – | 0.151 (72) | +0.151 |
| `CPY hop_wide` | 0.322 (8) | 0.192 (8) | -0.130 |
| `ADD node` | 0.437 (84) | 0.312 (84) | -0.124 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.348 (36) | 0.231 (36) | -0.118 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.089 (4) | +0.089 |
| `CONT node_(view)_(transposed)_(cont)` | 0.088 (4) | – | -0.088 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.632 (18) | 4.701 (18) | +0.069 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `SILU node` | 0.247 (98) | 0.179 (98) | -0.068 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.534 (48) | 2.473 (48) | -0.061 |
| `SCALE node` | 0.335 (111) | 0.281 (110) | -0.054 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.845 (13) | 1.897 (13) | +0.052 |
| `SOFTPLUS a_softplus` | 0.124 (36) | 0.075 (36) | -0.049 |
| `DSV4_HC_PRE hc_mixed` | 0.545 (96) | 0.498 (96) | -0.046 |
| `MUL gate` | 0.137 (36) | 0.093 (36) | -0.044 |
| `MUL_MAT ssm_out:q5_K:6144x2560` | 0.526 (3) | 0.568 (3) | +0.042 |
| `ROPE+SET_ROWS Kcur` | 0.030 (12) | 0.059 (12) | +0.029 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.605 (48) | 2.576 (48) | -0.029 |
| `SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV ffn_moe_probs` | 0.550 (48) | 0.522 (48) | -0.028 |
| `MUL_MAT hc_attn_up:bf16:320x10240` | 2.597 (48) | 2.569 (48) | -0.028 |
| `RMS_NORM+MUL norm` | 0.143 (48) | 0.170 (48) | +0.027 |
| `MUL+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD ffn_moe_weighted` | 0.307 (48) | 0.282 (48) | -0.025 |
| `RMS_NORM+MUL+SIGMOID+MUL norm` | 0.240 (36) | 0.264 (36) | +0.024 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.012 (1) | +0.012 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.008 (1) | +0.008 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.008 (1) | +0.008 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| **every launch group** | **91.68** | **91.46** | **-0.22** |

**d4096s** (launch groups that differ by 0.02 ms a pass or more, or run in one arm only)

| Launch group | pre | rsr | rsr − pre |
|---|---:|---:|---:|
| `GATED_DELTA_NET+CPY node` | 8.935 (36) | – | -8.935 |
| `GATED_DELTA_NET+CPY+CPY+CPY+CPY+CPY node` | – | 6.080 (36) | +6.080 |
| `GET_ROWS node` | 0.082 (14) | 2.082 (195) | +2.000 |
| `CONCAT node` | 0.141 (13) | 0.939 (49) | +0.798 |
| `CONT conv_input` | – | 0.776 (37) | +0.776 |
| `GDN_CONV+CPY gdn_conv` | 0.753 (36) | – | -0.753 |
| `SSM_CONV+SILU conv_output_raw` | – | 0.198 (36) | +0.198 |
| `RMS_NORM+SCALE node` | – | 0.155 (72) | +0.155 |
| `ADD node` | 0.460 (84) | 0.330 (84) | -0.130 |
| `CPY hop_wide` | 0.307 (8) | 0.193 (8) | -0.114 |
| `MUL_MAT ssm_alpha:bf16:2560x48` | 0.346 (36) | 0.234 (36) | -0.112 |
| `CONT conv_input-1_(view)_(transposed)_(cont)` | – | 0.089 (4) | +0.089 |
| `CONT node_(view)_(transposed)_(cont)` | 0.087 (4) | – | -0.087 |
| `SILU node` | 0.247 (98) | 0.178 (98) | -0.069 |
| `SET_ROWS cache_ple_r_l1_(view)_(view)` | 0.068 (1) | – | -0.068 |
| `MUL_MAT attn_qkv:q3_K:2560x10240` | 4.635 (18) | 4.702 (18) | +0.067 |
| `MUL_MAT hc_attn_down:bf16:10240x320` | 2.587 (48) | 2.536 (48) | -0.051 |
| `MUL_MAT ffn_gate_inp:f32:2560x512` | 2.460 (48) | 2.413 (48) | -0.047 |
| `MUL gate` | 0.139 (36) | 0.092 (36) | -0.047 |
| `MUL_MAT hc_ffn_up:bf16:320x10240` | 2.622 (48) | 2.577 (48) | -0.045 |
| `RMS_NORM+MUL+SIGMOID+MUL norm` | 0.245 (36) | 0.289 (36) | +0.045 |
| `RMS_NORM+MUL norm` | 0.135 (48) | 0.172 (48) | +0.037 |
| `MUL_MAT attn_qkv:iq4_xs:2560x10240` | 1.849 (13) | 1.885 (13) | +0.036 |
| `SOFTPLUS a_softplus` | 0.112 (36) | 0.078 (36) | -0.034 |
| `SCALE node` | 0.325 (115) | 0.293 (114) | -0.031 |
| `SOFT_MAX+ARGSORT+GET_ROWS+SUM_ROWS+CLAMP+DIV ffn_moe_probs` | 0.553 (48) | 0.522 (48) | -0.031 |
| `RMS_NORM+MUL node` | 0.633 (100) | 0.602 (100) | -0.031 |
| `MUL_MAT ssm_beta:bf16:2560x48` | 0.179 (36) | 0.149 (36) | -0.030 |
| `MUL+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD+ADD ffn_moe_weighted` | 0.307 (48) | 0.279 (48) | -0.028 |
| `MUL_MAT hc_ffn_down:bf16:10240x320` | 2.513 (48) | 2.485 (48) | -0.028 |
| `ROPE+SET_ROWS Kcur` | 0.028 (12) | 0.055 (12) | +0.027 |
| `DSV4_HC_PRE hc_mixed` | 0.548 (96) | 0.523 (96) | -0.025 |
| `MUL_MAT hc_attn_up:bf16:320x10240` | 2.593 (48) | 2.568 (48) | -0.025 |
| `MUL_MAT ssm_out:q5_K:6144x2560` | 0.525 (3) | 0.550 (3) | +0.025 |
| `ROPE Qcur` | 0.046 (12) | 0.069 (12) | +0.022 |
| `CPY cache_r_l25_(reshaped)_(view)_(copy_of__(view))` | – | 0.019 (1) | +0.019 |
| `CPY cache_r_l29_(reshaped)_(view)_(copy_of__(view))` | – | 0.015 (1) | +0.015 |
| `CPY cache_r_l46_(reshaped)_(view)_(copy_of__(view))` | – | 0.014 (1) | +0.014 |
| `CPY cache_ple_r_l1_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_r_l40_(reshaped)_(view)_(copy_of__(view))` | – | 0.007 (1) | +0.007 |
| `CPY cache_r_l18_(reshaped)_(view)_(copy_of__(view))` | – | 0.006 (1) | +0.006 |
| `CPY cache_r_l12_(reshaped)_(view)_(copy_of__(view))` | – | 0.005 (1) | +0.005 |
| **every launch group** | **91.61** | **91.48** | **-0.13** |

## 6. By the kept tokens a pass replays (the step trace's count from the step before)

**d0p1** (hpre1: 108 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hpre2: 108 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hrsr1: 108 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hrsr2: 108 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 84.01 (76) | 8.88 (76) | 0.83 (76) | 83.08 (76) | 83.77 (76) | 5.40 (76) | 1.39 (76) | 82.45 (76) |
| 2 | 84.08 (46) | 8.89 (46) | 0.84 (46) | 83.41 (46) | 84.04 (46) | 5.62 (46) | 1.40 (46) | 82.93 (46) |
| 3 | 83.41 (22) | 8.89 (22) | 0.82 (22) | 82.74 (22) | 83.69 (22) | 5.95 (22) | 1.41 (22) | 82.57 (22) |
| 4 | 88.00 (66) | 8.90 (66) | 0.83 (66) | 83.37 (66) | 88.81 (66) | 6.23 (66) | 1.41 (66) | 83.56 (66) |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 82.17 | 1.252 | 105 |
| gpre1 | GATED_DELTA_NET (group profile) | 8.87 | 0.008 | 105 |
| gpre1 | the pass (group profile) | 83.12 | 0.054 | 105 |
| hpre2 | verify pass GPU time (host profile) | 82.30 | 1.263 | 105 |
| gpre2 | GATED_DELTA_NET (group profile) | 8.87 | 0.006 | 105 |
| gpre2 | the pass (group profile) | 83.00 | 0.069 | 105 |
| hrsr1 | verify pass GPU time (host profile) | 81.56 | 1.609 | 105 |
| grsr1 | GATED_DELTA_NET (group profile) | 5.10 | 0.281 | 105 |
| grsr1 | the pass (group profile) | 82.17 | 0.319 | 105 |
| hrsr2 | verify pass GPU time (host profile) | 81.62 | 1.609 | 105 |
| grsr2 | GATED_DELTA_NET (group profile) | 5.09 | 0.283 | 105 |
| grsr2 | the pass (group profile) | 82.07 | 0.354 | 105 |

**d0p2** (hpre1: 107 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hpre2: 107 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hrsr1: 107 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens; hrsr2: 107 steps matched to the trace's last lines but one, 107 of them verify batches of 4 tokens)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 83.94 (74) | 8.89 (74) | 0.83 (74) | 83.10 (74) | 83.61 (74) | 5.40 (74) | 1.42 (74) | 82.50 (74) |
| 2 | 84.02 (44) | 8.91 (44) | 0.84 (44) | 83.45 (44) | 83.91 (44) | 5.63 (44) | 1.42 (44) | 83.06 (44) |
| 3 | 83.50 (24) | 8.92 (24) | 0.84 (24) | 82.93 (24) | 83.70 (24) | 5.96 (24) | 1.45 (24) | 82.85 (24) |
| 4 | 84.29 (66) | 8.92 (66) | 0.81 (66) | 83.70 (66) | 84.82 (66) | 6.25 (66) | 1.42 (66) | 83.88 (66) |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 83.77 | 0.102 | 104 |
| gpre1 | GATED_DELTA_NET (group profile) | 8.88 | 0.011 | 104 |
| gpre1 | the pass (group profile) | 82.96 | 0.163 | 104 |
| hpre2 | verify pass GPU time (host profile) | 83.84 | 0.076 | 104 |
| gpre2 | GATED_DELTA_NET (group profile) | 8.89 | 0.006 | 104 |
| gpre2 | the pass (group profile) | 82.93 | 0.172 | 104 |
| hrsr1 | verify pass GPU time (host profile) | 83.16 | 0.376 | 104 |
| grsr1 | GATED_DELTA_NET (group profile) | 5.10 | 0.287 | 104 |
| grsr1 | the pass (group profile) | 82.08 | 0.420 | 104 |
| hrsr2 | verify pass GPU time (host profile) | 83.17 | 0.380 | 104 |
| grsr2 | GATED_DELTA_NET (group profile) | 5.11 | 0.284 | 104 |
| grsr2 | the pass (group profile) | 82.06 | 0.438 | 104 |

**d0s** (hpre1: 96 steps matched to the trace's last lines but one, 96 of them verify batches of 4 tokens; hpre2: 96 steps matched to the trace's last lines but one, 96 of them verify batches of 4 tokens; hrsr1: 96 steps matched to the trace's last lines but one, 96 of them verify batches of 4 tokens; hrsr2: 96 steps matched to the trace's last lines but one, 96 of them verify batches of 4 tokens)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 84.15 (54) | 8.91 (54) | 0.82 (54) | 83.40 (54) | 83.85 (54) | 5.41 (54) | 1.42 (54) | 82.66 (54) |
| 2 | 83.54 (20) | 8.94 (20) | 0.80 (20) | 83.26 (20) | 83.47 (20) | 5.64 (20) | 1.44 (20) | 82.66 (20) |
| 3 | 84.62 (44) | 8.95 (44) | 0.83 (44) | 83.77 (44) | 84.98 (44) | 5.98 (44) | 1.45 (44) | 83.53 (44) |
| 4 | 83.77 (68) | 8.92 (68) | 0.83 (68) | 83.31 (68) | 84.30 (68) | 6.25 (68) | 1.42 (68) | 83.44 (68) |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 84.31 | -0.075 | 93 |
| gpre1 | GATED_DELTA_NET (group profile) | 8.91 | 0.006 | 93 |
| gpre1 | the pass (group profile) | 83.44 | -0.004 | 93 |
| hpre2 | verify pass GPU time (host profile) | 84.17 | -0.061 | 93 |
| gpre2 | GATED_DELTA_NET (group profile) | 8.92 | 0.003 | 93 |
| gpre2 | the pass (group profile) | 83.46 | -0.005 | 93 |
| hrsr1 | verify pass GPU time (host profile) | 83.72 | 0.201 | 93 |
| grsr1 | GATED_DELTA_NET (group profile) | 5.12 | 0.284 | 93 |
| grsr1 | the pass (group profile) | 82.37 | 0.291 | 93 |
| hrsr2 | verify pass GPU time (host profile) | 83.61 | 0.229 | 93 |
| grsr2 | GATED_DELTA_NET (group profile) | 5.12 | 0.283 | 93 |
| grsr2 | the pass (group profile) | 82.38 | 0.288 | 93 |

**d4096p1** (hpre1: 87 steps matched to the trace's last lines but one, 86 of them verify batches of 4 tokens; gpre1: 89 steps against hpre1's 87: not matched; hpre2: 87 steps matched to the trace's last lines but one, 86 of them verify batches of 4 tokens; gpre2: 89 steps against hpre2's 87: not matched; hrsr1: 87 steps matched to the trace's last lines but one, 86 of them verify batches of 4 tokens; grsr1: 89 steps against hrsr1's 87: not matched; hrsr2: 87 steps matched to the trace's last lines but one, 86 of them verify batches of 4 tokens; grsr2: 89 steps against hrsr2's 87: not matched)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 101.47 (26) | – | – | – | 101.60 (26) | – | – | – |
| 2 | 92.07 (42) | – | – | – | 91.94 (42) | – | – | – |
| 3 | 92.02 (28) | – | – | – | 92.15 (28) | – | – | – |
| 4 | 92.59 (72) | – | – | – | 93.04 (72) | – | – | – |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 99.21 | -1.916 | 84 |
| hpre2 | verify pass GPU time (host profile) | 99.33 | -1.940 | 84 |
| hrsr1 | verify pass GPU time (host profile) | 98.99 | -1.765 | 84 |
| hrsr2 | verify pass GPU time (host profile) | 99.01 | -1.760 | 84 |

**d4096p2** (hpre1: 89 steps matched to the trace's last lines but one, 88 of them verify batches of 4 tokens; hpre2: 89 steps matched to the trace's last lines but one, 88 of them verify batches of 4 tokens; hrsr1: 89 steps matched to the trace's last lines but one, 88 of them verify batches of 4 tokens; hrsr2: 89 steps matched to the trace's last lines but one, 88 of them verify batches of 4 tokens)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 92.07 (28) | 8.78 (28) | 0.83 (28) | 91.12 (28) | 91.54 (28) | 5.38 (28) | 1.40 (28) | 90.56 (28) |
| 2 | 92.14 (42) | 8.93 (42) | 0.84 (42) | 91.57 (42) | 91.97 (42) | 5.65 (42) | 1.38 (42) | 91.05 (42) |
| 3 | 92.07 (24) | 8.93 (24) | 0.84 (24) | 91.53 (24) | 92.26 (24) | 5.99 (24) | 1.40 (24) | 91.39 (24) |
| 4 | 92.85 (78) | 8.94 (78) | 0.82 (78) | 92.03 (78) | 93.30 (78) | 6.27 (78) | 1.37 (78) | 92.17 (78) |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 91.91 | 0.192 | 86 |
| gpre1 | GATED_DELTA_NET (group profile) | 8.80 | 0.039 | 86 |
| gpre1 | the pass (group profile) | 90.82 | 0.299 | 86 |
| hpre2 | verify pass GPU time (host profile) | 91.35 | 0.370 | 86 |
| gpre2 | GATED_DELTA_NET (group profile) | 8.80 | 0.037 | 86 |
| gpre2 | the pass (group profile) | 90.98 | 0.257 | 86 |
| hrsr1 | verify pass GPU time (host profile) | 90.75 | 0.595 | 86 |
| grsr1 | GATED_DELTA_NET (group profile) | 5.07 | 0.299 | 86 |
| grsr1 | the pass (group profile) | 90.05 | 0.511 | 86 |
| hrsr2 | verify pass GPU time (host profile) | 90.84 | 0.619 | 86 |
| grsr2 | GATED_DELTA_NET (group profile) | 5.06 | 0.302 | 86 |
| grsr2 | the pass (group profile) | 89.88 | 0.573 | 86 |

**d4096s** (hpre1: 76 steps matched to the trace's last lines but one, 76 of them verify batches of 4 tokens; hpre2: 76 steps matched to the trace's last lines but one, 76 of them verify batches of 4 tokens; hrsr1: 76 steps matched to the trace's last lines but one, 76 of them verify batches of 4 tokens; hrsr2: 76 steps matched to the trace's last lines but one, 76 of them verify batches of 4 tokens)

| Replayed tokens | pre: verify GPU (host), ms (steps) | pre: GATED_DELTA_NET (group) | pre: conv, q/k norms, state rows (group) | pre: the pass (group) | rsr: verify GPU (host) | rsr: GATED_DELTA_NET (group) | rsr: conv, q/k norms, state rows (group) | rsr: the pass (group) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | – | – | – | – | – | – | – | – |
| 1 | 92.30 (14) | 8.93 (14) | 0.84 (14) | 91.73 (14) | 91.91 (14) | 5.41 (14) | 1.43 (14) | 91.07 (14) |
| 2 | 91.82 (16) | 8.94 (16) | 0.84 (16) | 91.64 (16) | 91.63 (16) | 5.67 (16) | 1.39 (16) | 90.83 (16) |
| 3 | 91.94 (18) | 8.94 (18) | 0.81 (18) | 91.35 (18) | 92.09 (18) | 5.98 (18) | 1.35 (18) | 91.19 (18) |
| 4 | 92.41 (98) | 8.94 (98) | 0.83 (98) | 91.83 (98) | 92.88 (98) | 6.26 (98) | 1.40 (98) | 91.93 (98) |

| Load | What | ms at 0 replayed tokens (fit) | ms a replayed token (fit) | steps |
|---|---:|---:|---:|---:|
| hpre1 | verify pass GPU time (host profile) | 91.92 | 0.109 | 73 |
| gpre1 | GATED_DELTA_NET (group profile) | 8.94 | -0.003 | 73 |
| gpre1 | the pass (group profile) | 91.30 | 0.114 | 73 |
| hpre2 | verify pass GPU time (host profile) | 91.74 | 0.157 | 73 |
| gpre2 | GATED_DELTA_NET (group profile) | 8.92 | 0.004 | 73 |
| gpre2 | the pass (group profile) | 91.70 | 0.029 | 73 |
| hrsr1 | verify pass GPU time (host profile) | 91.10 | 0.423 | 73 |
| grsr1 | GATED_DELTA_NET (group profile) | 5.11 | 0.287 | 73 |
| grsr1 | the pass (group profile) | 90.44 | 0.365 | 73 |
| hrsr2 | verify pass GPU time (host profile) | 91.10 | 0.439 | 73 |
| grsr2 | GATED_DELTA_NET (group profile) | 5.12 | 0.286 | 73 |
| grsr2 | the pass (group profile) | 90.24 | 0.403 | 73 |

## 7. The typical verify pass by kernel kind (pass_table.py's groups), ms a pass, every card, the mean over verify_parts.py's typical steps

**d0p1**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.89, 8.89 | 5.77, 5.76 | -3.13 | 0.01 | gain |
| short convolution, conv-state write | 0.75, 0.77 | 1.22, 1.23 | +0.47 | 0.01 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.16, 0.17 | +0.17 | 0.01 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 73.51, 73.41 | 75.75, 75.71 | +2.27 | 0.09 | loss |
| the pass | 83.23, 83.14 | 82.91, 82.88 | -0.29 | 0.08 | gain |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2385, 2385 | 2744, 2744 | +359 | 0 |  |
| typical passes | 104, 104 | 104, 104 |  |  |  |

**d0p2**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.91, 8.91 | 5.78, 5.78 | -3.13 | 0.00 | gain |
| short convolution, conv-state write | 0.76, 0.75 | 1.23, 1.26 | +0.49 | 0.03 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.17, 0.17 | +0.17 | 0.00 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 73.59, 73.59 | 75.88, 75.86 | +2.28 | 0.02 | loss |
| the pass | 83.33, 83.32 | 83.06, 83.08 | -0.25 | 0.02 | gain |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2385, 2385 | 2744, 2744 | +359 | 0 |  |
| typical passes | 103, 103 | 103, 103 |  |  |  |

**d0s**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.92, 8.93 | 5.88, 5.88 | -3.05 | 0.00 | gain |
| short convolution, conv-state write | 0.75, 0.75 | 1.23, 1.23 | +0.48 | 0.00 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.19, 0.19 | +0.19 | 0.01 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 73.69, 73.70 | 75.85, 75.84 | +2.16 | 0.01 | loss |
| the pass | 83.43, 83.45 | 83.16, 83.16 | -0.29 | 0.02 | gain |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2401, 2401 | 2760, 2760 | +359 | 0 |  |
| typical passes | 92, 92 | 92, 92 |  |  |  |

**d4096p1**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.93, 8.93 | 5.93, 5.93 | -3.00 | 0.00 | gain |
| short convolution, conv-state write | 0.77, 0.78 | 1.18, 1.23 | +0.43 | 0.05 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.17, 0.18 | +0.17 | 0.01 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 81.98, 82.01 | 84.27, 84.21 | +2.25 | 0.06 | loss |
| the pass | 91.75, 91.79 | 91.55, 91.56 | -0.22 | 0.04 | gain |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2385, 2385 | 2744, 2744 | +359 | 0 |  |
| typical passes | 84, 84 | 84, 84 |  |  |  |

**d4096p2**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.93, 8.93 | 5.94, 5.94 | -2.99 | 0.01 | gain |
| short convolution, conv-state write | 0.75, 0.76 | 1.19, 1.22 | +0.45 | 0.03 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.16, 0.17 | +0.16 | 0.00 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 82.03, 82.07 | 84.30, 84.29 | +2.24 | 0.04 | loss |
| the pass | 91.78, 91.83 | 91.60, 91.62 | -0.20 | 0.05 | gain |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2385, 2385 | 2744, 2744 | +359 | 0 |  |
| typical passes | 84, 84 | 84, 84 |  |  |  |

**d4096s**

| Kind | gpre1, gpre2 | grsr1, grsr2 | rsr − pre | spread | class |
|---|---:|---:|---:|---:|---:|
| GATED_DELTA_NET (recurrence, fused copies) | 8.94, 8.93 | 6.08, 6.08 | -2.85 | 0.01 | gain |
| short convolution, conv-state write | 0.75, 0.75 | 1.22, 1.22 | +0.47 | 0.01 | loss |
| q and k normalization (upstream's) | 0.00, 0.00 | 0.17, 0.17 | +0.17 | 0.00 | loss |
| other recurrent-state rows | 0.07, 0.07 | 0.01, 0.01 | -0.07 | 0.00 | gain |
| everything else | 81.92, 82.03 | 84.19, 84.13 | +2.18 | 0.12 | loss |
| the pass | 91.68, 91.80 | 91.67, 91.60 | -0.10 | 0.12 | negligible |
| GATED_DELTA_NET launch groups | 36, 36 | 36, 36 | +0 | 0 |  |
| launch groups | 2401, 2401 | 2760, 2760 | +359 | 0 |  |
| typical passes | 73, 73 | 73, 73 |  |  |  |

