# Which kernels one IQ2 expert product launches (C1189)

One `test-backend-ops` case per type under `nsys profile -t cuda` ([run/checks.sh](run/checks.sh), step `trace`):
`MUL_MAT_ID(type_a=<type>, n_mats=32, n_used=10, b=0, m=640, n=512, k=2560)`, Qwen3.8-Flash-Next's routed gate/up shape
at 512 tokens, on build B (the P106's compute-6.1 PTX, MMQ forced, the DP4A tile table), on one V100. Kernel names and
counts only; nothing here is a timing. Every run passed its case (1/1).

| Type | `GGML_CUDA_MMQ_IQ2_PRMT` | Kernels (one launch each) | Kernel launches | `cudaStreamSynchronize` |
|---|---|---|---|---|
| IQ2_XXS | unset | `mul_mat_q<(ggml_type)16, 64, false, …>`, `quantize_mmq_q8_1<D4>`, `mm_ids_helper<10>`, `k_skip_ids_zero_rows`, `k_skip_ids_fix` | 5 | 547 |
| IQ2_XXS | `2` | the same | 5 | 547 |
| IQ2_XS | unset | `mul_mat_q<(ggml_type)17, 64, false, …>` and the same four | 5 | 547 |
| IQ2_XS | `2` | the same | 5 | 547 |
| IQ2_S | unset | `mul_mat_q<(ggml_type)22, 64, false, …>` and the same four | 5 | 547 |
| IQ2_S | `2` | the same | 5 | 547 |

- **The launches are the same both ways:** the switch changes no launch, tile size or wait, only which copy of the
  kernel runs. The PRMT copies have the same names as upstream's (each lives in its own translation unit), so a trace
  cannot tell them apart.
- **Which copy ran** shows in the INFO lines: every run with the switch on logged
  `GGML_CUDA_MMQ_IQ2_PRMT: first prompt product of <type> with the PRMT tile loader`, which only the PRMT units' entry
  prints, and that entry can launch only its own unit's kernels. The test fault in [checks.tsv](checks.tsv) shows it
  on the cards' side: with a wrong selector compiled into the PRMT units only, the same products fail with the switch
  on and pass with it unset.
- The CUDA call counts cover the whole test run, so the test's own copies back to the host are in them.
