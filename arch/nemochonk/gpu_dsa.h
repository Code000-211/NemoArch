#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <stdexcept>
#include "nemo_chain.h"

namespace nemo::gpu {
namespace dsa_detail {
#ifdef NEMO_TP2
constexpr int heads = 8;
#else
constexpr int heads = 16;
#endif
constexpr int dim = 256, idim = 128, iheads = 4, top = 2048;

// gfx1201 wave32. All lanes participate; lane zero owns the result.
__device__ inline float sum32(float x) {
    for (int i = 16; i; i >>= 1) x += __shfl_down(x, i, 32);
    return x;
}

static __device__ void append(float* keys, float* vals, float* index,
                              const float* k, const float* v, const float* ik,
                              const uint16_t* gain, const uint16_t* bias, const int* position) {
    if(position) {keys+=*position*dim; vals+=*position*dim; index+=*position*idim;}
    const int j = threadIdx.x;
    keys[j] = k[j];
    vals[j] = v[j];
    if (j >= 32) return;
    float x[4], mean = 0, var = 0;
    for (int i = 0; i < 4; ++i) mean += (x[i] = ik[j + i * 32]);
    mean = __shfl(sum32(mean), 0, 32) / idim;
    for (float& a : x) {
        a -= mean;
        var += a * a;
    }
    float inv = rsqrtf(__shfl(sum32(var), 0, 32) / idim + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        int d = j + i * 32;
        index[d] = x[i] * inv * bf(gain[d]) + bf(bias[d]);
    }
}

static __device__ void rank_scores(int n, const float* index, const float* iq,
                                   const float* weights, float* scores,const int* position) {
    if(position) n=*position+1;
    int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (t >= n) return;
    float score = 0;
    for (int h = 0; h < iheads; ++h) {
        float dot = 0;
        for (int j = lane; j < idim; j += 32)
            dot += index[t * idim + j] * iq[h * idim + j];
        score += weights[h] * fmaxf(sum32(dot), 0.f);
    }
    if (!lane) scores[t] = score;
}

// One block, one thread per disjoint pair (striding if needed). Pad with
// invalid row IDs, then restore chronological order in the winning prefix.
static __device__ void select_rows(int n, int padded, const float* scores, int* rows,const int* position) {
    if(position) n=*position+1;
    __shared__ int ids[8192];
    for (int i = threadIdx.x; i < padded; i += blockDim.x) ids[i] = i;
    __syncthreads();
#ifdef NEMO_FAST_SELECT
    constexpr int passes = 1;
#else
    constexpr int passes = 2;
#endif
    for (int pass = 0; pass < passes; ++pass) {
        int count = pass ? top : padded;
        for (int width = 2; width <= count; width *= 2) {
            for (int gap = width / 2; gap; gap /= 2) {
                int pairs = count / 2;
#ifdef NEMO_FAST_SELECT
                // The first split of the final bitonic merge decides membership.
                // For 8192 inputs its two sorted runs are the winning halves
                // of opposite-direction 4096 merges, at the two outer ends.
                if (width == count && gap != top) continue;
                if (width == count || (width == 2 * top && gap < top)) pairs = top;
#endif
                for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
                    int i = p + (p & -gap);
                    int j = i + gap;
#ifdef NEMO_FAST_SELECT
                    if (width == count) j = i + count - top;
                    else if (width == 2 * top && gap < top && i >= top) {
                        i += 2 * top;
                        j += 2 * top;
                    }
#endif
                    int a = ids[i], b = ids[j];
                    bool first = a < b;
                    if (!pass && a < n && b < n) {
                        float x = scores[a], y = scores[b];
                        first = x == y ? a < b : x > y;
                    }
                    if (first == bool(i & width)) {
                        ids[i] = b;
                        ids[j] = a;
                    }
                }
                __syncthreads();
            }
        }
    }
#ifdef NEMO_FAST_SELECT
    // Reuse discarded storage as a membership bitmap. One wave per 1024
    // rows computes exclusive output offsets, avoiding another bitonic sort.
    int t = threadIdx.x, lane = t % 32, wave = t / 32;
    int* bits = ids + top;
    int* totals = bits + 256;
    if (t < 256) bits[t] = 0;
    __syncthreads();
    for (int i = t; i < top; i += blockDim.x) {
        int id = ids[i];
        atomicOr(&bits[id / 32], int(1u << (id % 32)));
    }
    __syncthreads();
    unsigned mask = t < 256 ? bits[t] : 0u;
    int size = __popc(mask), prefix = size;
    for (int d = 1; d < 32; d *= 2) {
        int prev = __shfl_up(prefix, d, 32);
        if (lane >= d) prefix += prev;
    }
    if (lane == 31) totals[wave] = prefix;
    __syncthreads();
    if (t >= 256) return;
    int out = prefix - size;
    for (int w = 0; w < wave; ++w) out += totals[w];
    for (; mask; mask &= mask - 1) rows[out++] = t * 32 + __ffs(mask) - 1;
#else
    for (int i = threadIdx.x; i < top; i += blockDim.x) rows[i] = ids[i];
#endif
}

static __device__ void logits(int n, const int* rows, const float* keys,
                              const float* q, float* prob,const int* position) {
    if(position) n=min(*position+1,top);
    int i = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
    if (i >= n) return;
    int t = rows ? rows[i] : i, h = blockIdx.y;
    float dot = 0;
    for (int j = lane; j < dim; j += 32) dot += keys[t * dim + j] * q[h * dim + j];
    dot = sum32(dot);
    if (!lane) prob[h * n + i] = dot / 16.f;
}

#ifdef NEMO_AQL
// Preserve the 256-thread tree: fold strides 128, 64 and 32 in wave zero
// before finishing with shuffles. The caller must fence before reusing buf.
template<bool Max>
static __device__ __forceinline__ float reduce256(float x, float* buf) {
    int j = threadIdx.x;
    buf[j] = x;
    __syncthreads();
    if (j < 32) {
        float a = buf[j+32], b = buf[j+64], c = buf[j+96];
        x = Max ? fmaxf(x, buf[j+128]) : x + buf[j+128];
        a = Max ? fmaxf(a, buf[j+160]) : a + buf[j+160];
        b = Max ? fmaxf(b, buf[j+192]) : b + buf[j+192];
        c = Max ? fmaxf(c, buf[j+224]) : c + buf[j+224];
        x = Max ? fmaxf(x, b) : x + b;
        a = Max ? fmaxf(a, c) : a + c;
        x = Max ? fmaxf(x, a) : x + a;
        for (int s = 16; s; s >>= 1) {
            float y = __shfl_down(x, s, 32);
            x = Max ? fmaxf(x, y) : x + y;
        }
        if (!j) buf[0] = x;
    }
    __syncthreads();
    return buf[0];
}

// Each 32-column tile normalizes its own head's logits in registers, then
// shares the rounded probabilities across its waves without a global pass.
static __device__ __forceinline__ void normalize_tile(int n, const float* logits_in,
                                                       float* prob, float* partial) {
    int j = threadIdx.x;
    float x[top / 256], peak = -INFINITY;
    #pragma unroll
    for (int k = 0; k < top / 256; ++k) {
        int i = j + 256*k;
        if (i < n) {
            x[k] = logits_in[i];
            peak = fmaxf(peak, x[k]);
        }
    }
    peak = reduce256<true>(peak, partial);
    __syncthreads();
    float total = 0;
    #pragma unroll
    for (int k = 0; k < top / 256; ++k)
        if (j + 256*k < n) total += (x[k] = expf(x[k] - peak));
    total = reduce256<false>(total, partial);
    #pragma unroll
    for (int k = 0; k < top / 256; ++k) {
        int i = j + 256*k;
        if (i < n) prob[i] = x[k] / total;
    }
    __syncthreads();
}
#else
static __device__ void softmax(int n, float* prob,const int* position) {
    if(position) n=min(*position+1,top);
    __shared__ float buf[256];
    int j = threadIdx.x;
    prob += blockIdx.x * n;
    float peak = -INFINITY;
    for (int i = j; i < n; i += 256) peak = fmaxf(peak, prob[i]);
    buf[j] = peak;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (j < s) buf[j] = fmaxf(buf[j], buf[j+s]);
        __syncthreads();
    }
    peak = buf[0];
    __syncthreads();
    float total = 0;
    for (int i = j; i < n; i += 256) total += (prob[i] = expf(prob[i] - peak));
    buf[j] = total;
    __syncthreads();
    for (int s = 128; s; s >>= 1) {
        if (j < s) buf[j] += buf[j+s];
        __syncthreads();
    }
    for (int i = j; i < n; i += 256) prob[i] /= buf[0];
}

#endif

static __device__ __forceinline__ void mix_tile(int n, const int* rows, const float* vals,
                                                const float* prob, float* out, float* partial) {
    int j = threadIdx.x, d = blockIdx.x * 32 + j % 32, h = blockIdx.y;
    float sum = 0;
#ifdef NEMO_AQL
    #pragma unroll 4
#endif
    for (int i = j / 32; i < n; i += 8) {
        int t = rows ? rows[i] : i;
        sum += prob[i] * vals[t * dim + d];
    }
    partial[j] = sum;
    __syncthreads();
    if (j < 32) {
        for (int i = 1; i < 8; ++i) sum += partial[i * 32 + j];
        out[h * dim + d] = sum;
    }
}

#ifdef NEMO_AQL
static __device__ void softmax_mix(int n, const int* rows, const float* vals,
                                   const float* logits_in, float* out, const int* position) {
    if (position) n = min(*position+1, top);
    __shared__ float partial[256], prob[top];
    normalize_tile(n, logits_in + blockIdx.y * n, prob, partial);
    mix_tile(n, rows, vals, prob, out, partial);
}
#else
static __device__ void mix(int n, const int* rows, const float* vals,
                           const float* prob, float* out, const int* position) {
    if (position) n = min(*position+1, top);
    __shared__ float partial[256];
    mix_tile(n, rows, vals, prob + blockIdx.y * n, out, partial);
}
#endif
} // namespace dsa_detail

// Keep capacity fixed for the lifetime of state; all scratch follows the caches.
inline void run_dsa(void*& state, int pos, int capacity, const float* q, const float* k,
                    const float* v, const float* iq, const float* ik, const float* weights,
                    const uint16_t* knorm, const uint16_t* kbias, float* out,const int* position=nullptr) {
    using namespace dsa_detail;
    if (pos < 0 || pos >= capacity || capacity > 8192)
        throw std::invalid_argument("invalid DSA position or capacity");
    if (!state) {
        size_t floats = capacity * (2 * dim + idim + 1) + heads * top;
        check(hipMalloc(&state, floats * sizeof(float) + top * sizeof(int)));
    }
    float* keys = static_cast<float*>(state);
    float* vals = keys + capacity * dim;
    float* index = vals + capacity * dim;
    float* scores = index + capacity * idim;
    float* prob = scores + capacity;
    int* rows = nullptr;
    int offset=position?0:pos;
    NEMO_LAUNCH(append, 1, 256, keys + offset * dim, vals + offset * dim, index + offset * idim,
                k, v, ik, knorm, kbias,position);
    check(hipGetLastError());
    int n = position ? ((pos/256)+1)*256 : pos+1;
    if (n > top) {
        rows = reinterpret_cast<int*>(prob + heads * top);
        NEMO_LAUNCH(rank_scores, (n + 7) / 8, 256, n, index, iq, weights, scores,position);
        check(hipGetLastError());
        NEMO_LAUNCH(select_rows, 1, 512, n, n <= 4096 ? 4096 : 8192, scores, rows,position);
        check(hipGetLastError());
        n = top;
    }
    NEMO_LAUNCH(logits, dim3((n + 7) / 8, heads), 256, n, rows, keys, q, prob,position);
    check(hipGetLastError());
#ifdef NEMO_AQL
    NEMO_LAUNCH(softmax_mix, dim3(dim / 32, heads), 256, n, rows, vals, prob, out,position);
#else
    NEMO_LAUNCH(softmax, heads, 256, n, prob,position);
    check(hipGetLastError());
    NEMO_LAUNCH(mix, dim3(dim / 32, heads), 256, n, rows, vals, prob, out,position);
#endif
    check(hipGetLastError());
}
} // namespace nemo::gpu
