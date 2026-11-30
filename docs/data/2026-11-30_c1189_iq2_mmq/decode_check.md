# The PRMT decode against the formats' definition, every case (C1189)

[run/iq2_prmt_check.cu](run/iq2_prmt_check.cu) calls the decode of `mmq-iq2-prmt.cuh` the way the MMQ tile loaders
call it, once for every grid entry of each type with every pattern of its stored sign bits, and compares the 8 int8
values with the formats' definition: weight j is byte j of the grid entry, negated where sign j is set. IQ2_XXS and
IQ2_XS store 7 sign bits per 8 weights and the eighth is their parity (ggml's table `ksigns_iq2xs` spells the 8 out);
IQ2_S stores all 8. One CUDA thread per case, on one V100, built from the branch's sources (`21c41cb6f`) with CUDA
12.9.2 in two ways: the V100's own sm_70 machine code, and only the P106's compute-6.1 PTX, which the driver compiles
for the card.

| Type | Grid entries | Sign patterns | Cases | Wrong, sm_70 code | Wrong, compute-6.1 PTX |
|---|---|---|---|---|---|
| IQ2_XXS | 256 | 128 | 32,768 | 0 | 0 |
| IQ2_XS | 512 | 128 | 65,536 | 0 | 0 |
| IQ2_S | 1,024 | 256 | 262,144 | 0 | 0 |

So the decode gives every weight of every possible group exactly; a test of whole products (`test-backend-ops`, with an
error bound) could pass with a rare wrong weight, this cannot.

**The test fault.** The same check built with the reorder selector changed from `0x3120` to `0x3210` (weights 2, 3 and
4, 5 swapped) reports 31,552 of 32,768, 62,912 of 65,536 and 253,824 of 262,144 cases wrong (every case in which
signed weights 2 and 3 are not the same as weights 4 and 5), so the check sees a wrong decode.
