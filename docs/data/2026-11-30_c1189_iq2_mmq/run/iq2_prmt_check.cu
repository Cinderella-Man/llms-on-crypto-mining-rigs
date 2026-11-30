// C1189 (GGML_CUDA_MMQ_IQ2_PRMT): the PRMT decode of Miner Llama's mmq-iq2-prmt.cuh for every grid entry of IQ2_XXS (256),
// IQ2_XS (512) and IQ2_S (1,024) with every sign pattern (128, 128, 256), against the formats' definition: weight j of
// an 8-weight group is byte j of its grid entry, negated where sign j is set. IQ2_XXS and IQ2_XS store 7 sign bits and
// the eighth is their parity, as ggml's table ksigns_iq2xs spells out; IQ2_S stores all 8. The decode is called as the
// MMQ tile loaders call it (the 7 bits of IQ2_XXS as (aux32 >> 7l) & 0x7F, of IQ2_XS as q2 >> 9, IQ2_S's sign byte).
// One CUDA thread per (entry, signs); prints one line per type and exits 1 if any weight differs.
//
//   SRC=<Miner Llama tree>
//   nvcc -O3 -std=c++17 -arch=sm_70 -I$SRC/ggml/include -I$SRC/ggml/src -I$SRC/ggml/src/ggml-cuda iq2_prmt_check.cu -o check
//   (-arch=compute_61 builds only the P106's PTX, which the driver compiles for the card at hand)
#include <cstdint>
#include <cstdio>

#include <cuda_fp16.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "mmq-iq2-prmt.cuh"

struct result {
    unsigned int checked;
    unsigned int bad;
    unsigned int first_entry;
    unsigned int first_signs;
    int          lo;
    int          hi;
};

template <int T> // 0 IQ2_XXS, 1 IQ2_XS, 2 IQ2_S
__global__ void check(result * r) {
    const int e = blockIdx.x;  // grid entry
    const int s = threadIdx.x; // stored sign bits

    uint64_t g;
    uint32_t codes, pairs, s8;
    if (T == 0) {
        const uint32_t aux32 = (uint32_t) s << 7; // the 7 bits as group l = 1 of a block's aux32 holds them
        g     = iq2xxs_grid[e];
        codes = iq2xxs_prmt_codes[e];
        pairs = ggml_cuda_iq2_prmt_pairs7((aux32 >> 7) & 0x7F);
        s8    = ksigns_iq2xs[s];
    } else if (T == 1) {
        const uint16_t q2 = (uint16_t) (e | (s << 9));
        g     = iq2xs_grid[q2 & 0x1FF];
        codes = iq2xs_prmt_codes[q2 & 0x1FF];
        pairs = ggml_cuda_iq2_prmt_pairs7(q2 >> 9);
        s8    = ksigns_iq2xs[s];
    } else {
        g     = iq2s_grid[e];
        codes = iq2s_prmt_codes[e];
        pairs = ggml_cuda_iq2_prmt_pairs8((uint8_t) s);
        s8    = s;
    }

    int lo, hi;
    ggml_cuda_iq2_prmt_decode(codes, pairs, lo, hi);

    bool ok = true;
    for (int j = 0; j < 8; ++j) {
        const int b   = (int) ((g >> (8*j)) & 0xFF);
        const int ref = (s8 >> j) & 1 ? -b : b;
        const int got = (int8_t) ((uint32_t) (j < 4 ? lo : hi) >> (8*(j & 3)));
        ok = ok && got == ref;
    }
    atomicAdd(&r->checked, 1u);
    if (!ok && atomicAdd(&r->bad, 1u) == 0) {
        r->first_entry = e;
        r->first_signs = s;
        r->lo          = lo;
        r->hi          = hi;
    }
}

template <int T>
static bool run(const char * name, const int entries, const int signs) {
    result * r;
    if (cudaMallocManaged(&r, sizeof(result)) != cudaSuccess) {
        printf("%s: cudaMallocManaged failed\n", name);
        return false;
    }
    *r = {};
    check<T><<<entries, signs>>>(r);
    const cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("%s: %s\n", name, cudaGetErrorString(err));
        return false;
    }
    printf("%s\tentries %d\tsign patterns %d\tchecked %u\twrong %u", name, entries, signs, r->checked, r->bad);
    if (r->bad) {
        printf("\tfirst: entry %u signs %u got %08x %08x", r->first_entry, r->first_signs, (unsigned) r->lo, (unsigned) r->hi);
    }
    printf("\n");
    const bool ok = r->bad == 0 && r->checked == (unsigned) (entries * signs);
    cudaFree(r);
    return ok;
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("device %s, compute %d.%d\n", prop.name, prop.major, prop.minor);
    bool ok = true;
    ok = run<0>("iq2_xxs", 256, 128) && ok;
    ok = run<1>("iq2_xs", 512, 128) && ok;
    ok = run<2>("iq2_s", 1024, 256) && ok;
    printf("%s\n", ok ? "all equal" : "DIFFERENT");
    return ok ? 0 : 1;
}
