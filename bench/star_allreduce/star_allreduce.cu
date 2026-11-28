// star_allreduce: an all-reduce over every visible card through pinned host memory, driven by the cards themselves,
// for boards without peer-to-peer between cards (registry Q996).
//
// Each card runs one persistent kernel. Per round, every block of every card writes its slice of the card's partial
// result into mapped pinned host memory and raises a flag; one host thread waits for all flags, sums the cards'
// partials and raises a result flag; every block then reads the sum back and checks it. Two trips over each card's link
// a round, against NCCL's ring of 2 (N - 1) steps. The time of a round is the gap between the host's consecutive result
// flags, so it holds the whole exchange: the cards' writes and flags, the host's sum and the cards' reads.
//
// Usage: star_allreduce [-b BYTES,BYTES,...] [-r ROUNDS] [-w WARMUP] [-k BLOCKS]
//   BYTES   the partial's size per card (default 5120,20480,81920,327680,1310720), sent as F32 values
//   ROUNDS  timed rounds per size (default 2000, at most 200 for sizes above 256 KiB), WARMUP untimed rounds (100)
//   BLOCKS  blocks per card (default 4), each with its own slice and flag; all must be resident at once
// Output: one CSV line per size: cards,bytes,blocks,rounds,median_us,p10_us,p90_us,p99_us,mean_us,sum_median_us,errors
// Every value is an integer, so each sum is exact and every card checks every element of every round.
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(1);                                                                             \
        }                                                                                        \
    } while (0)

__host__ __device__ static inline float value_of(int card, int round, int j) {
    return (float) ((card + 1) + (j % 7) + (round % 5));
}

__global__ void star_kernel(float * part, volatile unsigned * part_flags, const volatile float * res,
                            const volatile unsigned * res_flag, int n, int rounds, int card, int ncards,
                            unsigned long long * errors) {
    const int b = blockIdx.x;
    const int chunk = (n + gridDim.x - 1) / gridDim.x;
    const int lo = b * chunk;
    const int hi = min(n, lo + chunk);
    const float base = (float) (ncards * (ncards + 1) / 2);
    unsigned long long bad = 0;
    for (int r = 0; r < rounds; ++r) {
        for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
            part[j] = value_of(card, r, j);
        }
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            part_flags[b] = (unsigned) (r + 1);
            __threadfence_system();
            while (*res_flag < (unsigned) (r + 1)) {
            }
        }
        __syncthreads();
        const float rr = (float) (r % 5);
        for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
            const float want = base + (float) ncards * ((float) (j % 7) + rr);
            if (res[j] != want) {
                bad++;
            }
        }
        __syncthreads();
    }
    if (bad) {
        atomicAdd(errors, bad);
    }
}

static double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    const size_t i = std::min(v.size() - 1, (size_t) (p * (v.size() - 1) + 0.5));
    return v[i];
}

int main(int argc, char ** argv) {
    std::vector<size_t> sizes = {5120, 20480, 81920, 327680, 1310720};
    int rounds_arg = 2000, warmup = 100, blocks = 4;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "-b")) {
            sizes.clear();
            std::string s = argv[i + 1];
            size_t p = 0;
            while (p < s.size()) {
                size_t q = s.find(',', p);
                if (q == std::string::npos) {
                    q = s.size();
                }
                sizes.push_back((size_t) atoll(s.substr(p, q - p).c_str()));
                p = q + 1;
            }
        } else if (!strcmp(argv[i], "-r")) {
            rounds_arg = atoi(argv[i + 1]);
        } else if (!strcmp(argv[i], "-w")) {
            warmup = atoi(argv[i + 1]);
        } else if (!strcmp(argv[i], "-k")) {
            blocks = atoi(argv[i + 1]);
        } else {
            fprintf(stderr, "unknown option %s\n", argv[i]);
            return 1;
        }
    }
    int ncards = 0;
    CK(cudaGetDeviceCount(&ncards));
    if (ncards < 1) {
        fprintf(stderr, "no card\n");
        return 1;
    }
    size_t max_bytes = 0;
    for (size_t s : sizes) {
        max_bytes = std::max(max_bytes, s);
    }
    const size_t max_n = max_bytes / sizeof(float);
    for (int c = 0; c < ncards; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    }
    CK(cudaSetDevice(0));
    float * parts = nullptr;        // ncards x max_n
    unsigned * part_flags = nullptr;  // ncards groups of blocks flags, each group on its own 64-byte line
    float * res = nullptr;
    unsigned * res_flag = nullptr;
    const unsigned flags_stride = 16;
    CK(cudaHostAlloc((void **) &parts, (size_t) ncards * max_n * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaHostAlloc((void **) &part_flags, (size_t) ncards * blocks * flags_stride * sizeof(unsigned),
                     cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaHostAlloc((void **) &res, max_n * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped));
    CK(cudaHostAlloc((void **) &res_flag, 64, cudaHostAllocPortable | cudaHostAllocMapped));
    std::vector<unsigned long long *> d_err(ncards);
    std::vector<cudaStream_t> streams(ncards);
    for (int c = 0; c < ncards; ++c) {
        CK(cudaSetDevice(c));
        CK(cudaMalloc(&d_err[c], sizeof(unsigned long long)));
        CK(cudaStreamCreateWithFlags(&streams[c], cudaStreamNonBlocking));
        cudaDeviceProp pr;
        CK(cudaGetDeviceProperties(&pr, c));
        fprintf(stderr, "card %d: %s, %d SMs, PCI %02x:%02x\n", c, pr.name, pr.multiProcessorCount, pr.pciBusID, pr.pciDeviceID);
    }
    printf("cards,bytes,blocks,rounds,median_us,p10_us,p90_us,p99_us,mean_us,sum_median_us,errors\n");
    for (size_t bytes : sizes) {
        const int n = (int) (bytes / sizeof(float));
        const int rounds = bytes > 262144 ? std::min(rounds_arg, 200) : rounds_arg;
        const int total = warmup + rounds;
        memset(part_flags, 0, (size_t) ncards * blocks * flags_stride * sizeof(unsigned));
        *(volatile unsigned *) res_flag = 0;
        for (int c = 0; c < ncards; ++c) {
            CK(cudaSetDevice(c));
            CK(cudaMemset(d_err[c], 0, sizeof(unsigned long long)));
            float * d_part = nullptr;
            unsigned * d_flags = nullptr;
            float * d_res = nullptr;
            unsigned * d_res_flag = nullptr;
            CK(cudaHostGetDevicePointer((void **) &d_part, parts + (size_t) c * max_n, 0));
            CK(cudaHostGetDevicePointer((void **) &d_flags, part_flags, 0));
            CK(cudaHostGetDevicePointer((void **) &d_res, res, 0));
            CK(cudaHostGetDevicePointer((void **) &d_res_flag, res_flag, 0));
            // card c's flags start at c * blocks * flags_stride (a line of their own); its blocks' flags follow each other
            star_kernel<<<blocks, 256, 0, streams[c]>>>(d_part, d_flags + (size_t) c * blocks * flags_stride, d_res,
                                                       d_res_flag, n, total, c, ncards, d_err[c]);
            CK(cudaGetLastError());
        }
        std::vector<double> period, sum_t;
        period.reserve(rounds);
        sum_t.reserve(rounds);
        auto last = std::chrono::steady_clock::now();
        bool hung = false;
        for (int r = 0; r < total && !hung; ++r) {
            const unsigned want = (unsigned) (r + 1);
            auto t_wait = std::chrono::steady_clock::now();
            for (int c = 0; c < ncards && !hung; ++c) {
                for (int b = 0; b < blocks; ++b) {
                    volatile unsigned * f = part_flags + (size_t) c * blocks * flags_stride + b;
                    while (*f < want) {
                        if (std::chrono::steady_clock::now() - t_wait > std::chrono::seconds(10)) {
                            fprintf(stderr, "round %d: card %d block %d gave no flag in 10 s\n", r, c, b);
                            hung = true;
                            break;
                        }
                    }
                    if (hung) {
                        break;
                    }
                }
            }
            if (hung) {
                break;
            }
            auto t0 = std::chrono::steady_clock::now();
            const float * p0 = parts;
            for (int j = 0; j < n; ++j) {
                float s = p0[j];
                for (int c = 1; c < ncards; ++c) {
                    s += parts[(size_t) c * max_n + j];
                }
                res[j] = s;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *(volatile unsigned *) res_flag = want;
            auto t1 = std::chrono::steady_clock::now();
            if (r >= warmup) {
                period.push_back(std::chrono::duration<double, std::micro>(t1 - last).count());
                sum_t.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
            }
            last = t1;
        }
        unsigned long long errs = 0;
        for (int c = 0; c < ncards; ++c) {
            CK(cudaSetDevice(c));
            if (!hung) {
                CK(cudaStreamSynchronize(streams[c]));
            }
            unsigned long long e = 0;
            if (!hung) {
                CK(cudaMemcpy(&e, d_err[c], sizeof(e), cudaMemcpyDeviceToHost));
            }
            errs += e;
        }
        if (hung || period.empty()) {
            printf("%d,%zu,%d,%d,hung,,,,,,\n", ncards, bytes, blocks, rounds);
            fflush(stdout);
            return 2;
        }
        double mean = 0;
        for (double v : period) {
            mean += v;
        }
        mean /= period.size();
        printf("%d,%zu,%d,%d,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%llu\n", ncards, bytes, blocks, rounds, pct(period, 0.5),
               pct(period, 0.1), pct(period, 0.9), pct(period, 0.99), mean, pct(sum_t, 0.5), errs);
        fflush(stdout);
    }
    return 0;
}
