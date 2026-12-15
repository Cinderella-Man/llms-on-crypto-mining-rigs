# C624: the lookahead's checks, as tables.py printed them

## The recurrent-state cases of `test-llama-context`

Models whose result is not SKIP in every case, per place and `LLAMA_RS_REPLAY`:

### processor, LLAMA_RS_REPLAY unset

| Model | rollback | rollback_bound | store_at | store_at_p | store_pend | store_pend_p | lookahead | lookahead_p |
|---|---|---|---|---|---|---|---|---|
| bailingmoe3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| clover_moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| deepseek4-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| deepseek41-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| falcon-h1-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| glm5-next-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| granitehybrid-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| inkling2-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| jamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| kimi-k3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-k31-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-linear-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| lfm2-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm2moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm3-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| mamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| mamba2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| metis16-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| minimax-01-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| nemotron_h-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| nemotron_h_moe-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| plamo2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen35-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen35moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen3next-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen4exp-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| zaya1-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| zonos3-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| passed (failed) | 16 (0) | 16 (0) | 28 (0) | 28 (0) | 16 (0) | 16 (0) | 14 (0) | 14 (0) |

### processor, LLAMA_RS_REPLAY set

| Model | rollback | rollback_bound | store_at | store_at_p | store_pend | store_pend_p | lookahead | lookahead_p |
|---|---|---|---|---|---|---|---|---|
| bailingmoe3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| clover_moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| deepseek4-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| deepseek41-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| falcon-h1-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| glm5-next-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| granitehybrid-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| inkling2-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| jamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| kimi-k3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-k31-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-linear-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| lfm2-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm2moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm3-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| mamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| mamba2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| metis16-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| minimax-01-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| nemotron_h-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| nemotron_h_moe-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| plamo2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen35-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen35moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen3next-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen4exp-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| zaya1-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| zonos3-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| passed (failed) | 16 (0) | 16 (0) | 28 (0) | 28 (0) | 16 (0) | 16 (0) | 14 (0) | 14 (0) |

### RTX 3090, LLAMA_RS_REPLAY unset

| Model | rollback | rollback_bound | store_at | store_at_p | store_pend | store_pend_p | lookahead | lookahead_p |
|---|---|---|---|---|---|---|---|---|
| bailingmoe3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| clover_moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| deepseek4-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| deepseek41-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| falcon-h1-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| glm5-next-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| granitehybrid-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| inkling2-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| jamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| kimi-k3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-k31-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-linear-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| lfm2-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm2moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm3-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| mamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| mamba2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| metis16-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| minimax-01-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| nemotron_h-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| nemotron_h_moe-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| plamo2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen35-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen35moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen3next-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen4exp-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| zaya1-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| zonos3-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| passed (failed) | 16 (0) | 16 (0) | 28 (0) | 28 (0) | 16 (0) | 16 (0) | 14 (0) | 14 (0) |

### RTX 3090, LLAMA_RS_REPLAY set

| Model | rollback | rollback_bound | store_at | store_at_p | store_pend | store_pend_p | lookahead | lookahead_p |
|---|---|---|---|---|---|---|---|---|
| bailingmoe3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| clover_moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| deepseek4-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| deepseek41-moe.gguf | OK | OK | OK | OK | OK | OK | SKIP | SKIP |
| falcon-h1-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| glm5-next-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| granitehybrid-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| inkling2-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| jamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| kimi-k3-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-k31-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| kimi-linear-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| lfm2-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm2moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| lfm3-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| mamba-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| mamba2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| metis16-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| minimax-01-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| nemotron_h-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| nemotron_h_moe-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| plamo2-dense.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen35-dense.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen35moe-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| qwen3next-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| qwen4exp-moe.gguf | OK | OK | OK | OK | OK | OK | OK | OK |
| zaya1-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| zonos3-moe.gguf | SKIP | SKIP | OK | OK | SKIP | SKIP | SKIP | SKIP |
| passed (failed) | 16 (0) | 16 (0) | 28 (0) | 28 (0) | 16 (0) | 16 (0) | 14 (0) | 14 (0) |

## The server loads: three requests per arm

| Pass | Request | Arm | Switches | Tokens | Token ids against `head` | Drafted | Accepted | Steps | Second windows | Held | Dropped |
|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| load | code | head | unset | 256 | the same | 236 | 176 |  | 0 | 0 | 0 |
| load | code | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 256 | the same | 346 | 202 | 53 | 47 | 28 | 19 |
| load | code | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 256 | the same | 362 | 202 | 53 | 51 | 28 | 23 |
| load | code | head-lanever | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2 | 256 | the same | 236 | 176 |  | 0 | 0 | 0 |
| load | code | head-replay | LLAMA_RS_REPLAY=1 | 256 | the same | 236 | 176 |  | 0 | 0 | 0 |
| load | code | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 256 | the same | 346 | 202 | 53 | 47 | 28 | 19 |
| load | code | head-la0-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_RS_REPLAY=1 | 256 | the same | 362 | 202 | 53 | 51 | 28 | 23 |
| load | code | base | unset | 256 | the same | 236 | 176 |  | 0 | 0 | 0 |
| load | prose | head | unset | 256 | the same | 270 | 164 |  | 0 | 0 | 0 |
| load | prose | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 256 | the same | 434 | 180 | 74 | 53 | 18 | 35 |
| load | prose | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 256 | the same | 496 | 182 | 72 | 70 | 20 | 50 |
| load | prose | head-lanever | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2 | 256 | the same | 270 | 164 |  | 0 | 0 | 0 |
| load | prose | head-replay | LLAMA_RS_REPLAY=1 | 256 | the same | 270 | 164 |  | 0 | 0 | 0 |
| load | prose | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 256 | the same | 434 | 180 | 74 | 53 | 18 | 35 |
| load | prose | head-la0-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_RS_REPLAY=1 | 256 | the same | 496 | 182 | 72 | 70 | 20 | 50 |
| load | prose | base | unset | 256 | the same | 270 | 164 |  | 0 | 0 | 0 |
| load | sampled | head | unset | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-lanever | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-replay | LLAMA_RS_REPLAY=1 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | head-la0-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_RS_REPLAY=1 | 1 |  | None | None |  | 0 | 0 | 0 |
| load | sampled | base | unset | 1 |  | None | None |  | 0 | 0 | 0 |
| load2 | code | head | unset | 256 | the same | 236 | 176 |  | 0 | 0 | 0 |
| load2 | code | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 256 | the same | 346 | 202 | 53 | 47 | 28 | 19 |
| load2 | code | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 256 | the same | 362 | 202 | 53 | 51 | 28 | 23 |
| load2 | code | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 256 | the same | 346 | 202 | 53 | 47 | 28 | 19 |
| load2 | prose | head | unset | 256 | the same | 270 | 164 |  | 0 | 0 | 0 |
| load2 | prose | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 256 | the same | 434 | 180 | 74 | 53 | 18 | 35 |
| load2 | prose | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 256 | the same | 496 | 182 | 72 | 70 | 20 | 50 |
| load2 | prose | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 256 | the same | 434 | 180 | 74 | 53 | 18 | 35 |
| load2 | sampled | head | unset | 256 |  | 237 | 175 |  | 0 | 0 | 0 |
| load2 | sampled | head-la | LLAMA_SPEC_LOOKAHEAD=1 | 256 |  | 270 | 213 | 41 | 37 | 29 | 8 |
| load2 | sampled | head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 256 |  | 297 | 212 | 43 | 42 | 28 | 14 |
| load2 | sampled | head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 256 |  | 270 | 213 | 41 | 37 | 29 | 8 |

## Card memory

| Arm | Switches | MiB after the load | MiB after the requests | State stores allocated (MiB) |
|---|---|---|---|---|
| head | unset | 14466 / 13712 / 16868 | 14584 / 13810 / 16976 |  |
| head-la | LLAMA_SPEC_LOOKAHEAD=1 | 14466 / 13712 / 16868 | 14748 / 13960 / 17116 |  |
| head-la0 | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 | 14466 / 13712 / 16868 | 14748 / 13960 / 17116 |  |
| head-lanever | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2 | 14466 / 13712 / 16868 | 14584 / 13810 / 16976 |  |
| head-replay | LLAMA_RS_REPLAY=1 | 14348 / 13604 / 16768 | 14470 / 13704 / 16878 |  |
| head-la-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_RS_REPLAY=1 | 14348 / 13604 / 16768 | 14516 / 13746 / 16916 |  |
| head-la0-replay | LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_RS_REPLAY=1 | 14348 / 13604 / 16768 | 14516 / 13746 / 16916 |  |
| base | unset | 14466 / 13712 / 16868 | 14584 / 13810 / 16976 |  |

- head-la: `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_REJECT_STOP=1 LLAMA_VERIFY_PREPARE=2 (this build reads 978 LLAMA_ and GGML_ names)`
- head-la: `LLAMA_SPEC_LOOKAHEAD: a step whose first 4 drafted tokens have a chain probability of 0.200 or more also verifies the next window's 3 (the draft chains on to 7 tokens); one call, cut after 4 tokens, where the state is stored on the cards; LLAMA_VERIFY_PREPARE is not used`
- head-la: `LLAMA_SPEC_LOOKAHEAD: the store of the state after a window holds 908 bytes of its own besides the rows`
- head-la0: `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_SPEC_REJECT_STOP=1 LLAMA_VERIFY_PREPARE=2 (this build reads 978 LLAMA_ and GGML_ names)`
- head-la0: `LLAMA_SPEC_LOOKAHEAD: a step whose first 4 drafted tokens have a chain probability of 0.000 or more also verifies the next window's 3 (the draft chains on to 7 tokens); one call, cut after 4 tokens, where the state is stored on the cards; LLAMA_VERIFY_PREPARE is not used`
- head-la0: `LLAMA_SPEC_LOOKAHEAD: the store of the state after a window holds 908 bytes of its own besides the rows`
- head-lanever: `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=2 LLAMA_SPEC_REJECT_STOP=1 LLAMA_VERIFY_PREPARE=2 (this build reads 978 LLAMA_ and GGML_ names)`
- head-lanever: `LLAMA_SPEC_LOOKAHEAD: a step whose first 4 drafted tokens have a chain probability of 2.000 or more also verifies the next window's 3 (the draft chains on to 7 tokens); one call, cut after 4 tokens, where the state is stored on the cards; LLAMA_VERIFY_PREPARE is not used`
- head-la-replay: `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_REJECT_STOP=1 LLAMA_VERIFY_PREPARE=2 (this build reads 978 LLAMA_ and GGML_ names)`
- head-la-replay: `LLAMA_SPEC_LOOKAHEAD: a step whose first 4 drafted tokens have a chain probability of 0.200 or more also verifies the next window's 3 (the draft chains on to 7 tokens); one call, cut after 4 tokens, where the state is stored on the cards; LLAMA_VERIFY_PREPARE is not used`
- head-la-replay: `LLAMA_SPEC_LOOKAHEAD: the store of the state after a window holds 1776 bytes of its own besides the rows`
- head-la0-replay: `LLAMA_SPEC_LOOKAHEAD=1 LLAMA_SPEC_LOOKAHEAD_FLOOR=0 LLAMA_SPEC_REJECT_STOP=1 LLAMA_VERIFY_PREPARE=2 (this build reads 978 LLAMA_ and GGML_ names)`
- head-la0-replay: `LLAMA_SPEC_LOOKAHEAD: a step whose first 4 drafted tokens have a chain probability of 0.000 or more also verifies the next window's 3 (the draft chains on to 7 tokens); one call, cut after 4 tokens, where the state is stored on the cards; LLAMA_VERIFY_PREPARE is not used`
- head-la0-replay: `LLAMA_SPEC_LOOKAHEAD: the store of the state after a window holds 1776 bytes of its own besides the rows`

