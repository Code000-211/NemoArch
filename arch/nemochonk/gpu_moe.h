#pragma once

#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include "nemo_chain.h"

namespace nemo::gpu {

struct Expert {
    const uint8_t *w1, *s1, *w2, *s2;
    float weight;
};

void launch_expand(const Expert*, const float*, float*);
void launch_project(const Expert*, const float*, float*);
void launch_expand_rows(const Expert*, const float*, float*, int, std::size_t);
void launch_project_rows(const Expert*, const float*, float*, int, std::size_t);

#if defined(NEMO_EXPAND) || defined(NEMO_PROJECT)
namespace moe_detail {

// Each pointer addresses a field of the first Scratch; grid.z selects the token.
template<class T>
__device__ __forceinline__ T* token_field(T* p, std::size_t stride) {
    return reinterpret_cast<T*>(reinterpret_cast<std::uintptr_t>(p) + blockIdx.z * stride);
}

#ifdef NEMO_TP2
// Each rank owns packed w1 rows and matching w2 columns (including scales).
// The routing-weighted projection is a partial sum for the caller to reduce.
inline constexpr int intermediate = 2048;
#else
inline constexpr int intermediate = 4096;
#endif

// Four E2M1 magnitudes index the high bytes of exact binary16 values.
// The corresponding low bytes are all zero.
__device__ __forceinline__ unsigned decode(unsigned q) {
#ifdef NEMO_DIRECT_FP32
    // Byte 3 contains sign and high seven exponent bits. Byte 2 is
    // one of 00, 40, 80 or c0 and is looked up separately.
    return __builtin_amdgcn_perm(0x40404040u, 0x3f3f3f00u, q & 0x07070707u)
           | ((q & 0x08080808u) << 4);
#else
    return __builtin_amdgcn_perm(0x46444240u, 0x3e3c3800u, q & 0x07070707u)
           | ((q & 0x08080808u) << 4);
#endif
}
#ifdef NEMO_DIRECT_FP32
__device__ __forceinline__ unsigned mantissa(unsigned q) {
    return __builtin_amdgcn_perm(0xc0804000u, 0xc0800000u, q & 0x07070707u);
}
#endif

__device__ __forceinline__ float unpack(unsigned bytes, int i) {
    return (float)__builtin_bit_cast(_Float16, (uint16_t)((bytes >> (8 * i)) << 8));
}

// One gfx1201 wave per row. Four adjacent lanes share a scale and load
// one contiguous 16-byte MXFP4 block between them.
template<int K>
__device__ __forceinline__ float row_dot(const uint8_t* w, const uint8_t* s,
                                         const float* x, int row, int lane) {
    float sum = 0.f;
#ifdef NEMO_PIPELINE
    // Prime the streaming weights; activations are shared across rows.
    unsigned next_q;
    __builtin_memcpy(&next_q, w + row * (K / 2) + lane * 4, sizeof(next_q));
    unsigned next_exp = s[row * (K / 32) + lane / 4];
#endif
#if defined(NEMO_UNROLL) || defined(NEMO_PIPELINE)
    static_assert(K >= 256 && K % 256 == 0);
    // Uniform trip count avoids a per-lane EXEC mask at the back edge.
#ifdef NEMO_UNROLL
    #pragma unroll NEMO_UNROLL
#else
    #pragma unroll 4
#endif
    for (unsigned tile = 0; tile < K / 256; ++tile) {
        const unsigned j = tile * 32 + lane;
#else
    #pragma unroll 4
    for (int j = lane; j < K / 8; j += 32) {
#endif
#ifdef NEMO_PIPELINE
        const unsigned q = next_q, exponent = next_exp;
        // Issue the next tile before decoding this one; never cross a row.
        if (tile + 1 < K / 256) {
            __builtin_memcpy(&next_q, w + row * (K / 2) + (j + 32) * 4, sizeof(next_q));
            next_exp = s[row * (K / 32) + (j + 32) / 4];
        }
#else
        unsigned q;
        __builtin_memcpy(&q, w + row * (K / 2) + j * 4, sizeof(q));
        const unsigned exponent = s[row * (K / 32) + j / 4];
#endif
        const unsigned even = decode(q), odd = decode(q >> 4);
        float dot = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
#ifdef NEMO_DIRECT_FP32
            unsigned pattern=0x04000c0cu + unsigned(i)*0x01010000u;
            float a=__uint_as_float(__builtin_amdgcn_perm(even,mantissa(q),pattern));
            float b=__uint_as_float(__builtin_amdgcn_perm(odd,mantissa(q>>4),pattern));
            dot+=a*x[j*8+2*i]+b*x[j*8+2*i+1];
#else
            dot += unpack(even, i) * x[j * 8 + 2 * i]
                 + unpack(odd, i) * x[j * 8 + 2 * i + 1];
#endif
        }
        // E8M0 reserves 255 for NaN; zero represents 2^-127.
#ifdef NEMO_NORMAL_SCALES
        // Only enabled together with the checkpoint preflight in decode.hip.
        const float scale = __uint_as_float(exponent << 23);
#else
        const float scale = __uint_as_float(exponent == 0 ? 0x00400000u :
                                            exponent == 255 ? 0x7fc00000u : exponent << 23);
#endif
        sum += dot * scale;
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1) sum += __shfl_down(sum, d, 32);
    return sum;
}

#ifdef NEMO_EXPAND
static __device__ void expand(const Expert* experts, const float* latent, float* hidden) {
    const int id = blockIdx.y, row = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const Expert& e = experts[id];
    const float v = row_dot<768>(e.w1, e.s1, latent, row, lane);
    if (!lane) {
        const float h = v <= 0.f ? 0.f : 16.f * tanhf(v / 16.f);
        hidden[id * intermediate + row] = h * h;
    }
}

static __device__ void expand_rows(const Expert* experts, const float* latent, float* hidden,
                                   std::size_t stride) {
    expand(token_field(experts, stride), token_field(latent, stride), token_field(hidden, stride));
}
#endif
#ifdef NEMO_PROJECT
// One workgroup per output, one wave per expert. Keep the final reduction
// in routing order without atomics or a global intermediate buffer.
static __device__ void project(const Expert* experts, const float* hidden, float* combined) {
    __shared__ float terms[10];
    const int id = threadIdx.x / 32, lane = threadIdx.x % 32;
    const Expert& e = experts[id];
    const float v = row_dot<intermediate>(e.w2, e.s2, hidden + id * intermediate, blockIdx.x, lane);
    if (!lane) terms[id] = e.weight * v;
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0.f;
        #pragma unroll
        for (int i = 0; i < 10; ++i) sum += terms[i];
        combined[blockIdx.x] = sum;
    }
}

static __device__ void project_rows(const Expert* experts, const float* hidden, float* combined,
                                    std::size_t stride) {
    project(token_field(experts, stride), token_field(hidden, stride), token_field(combined, stride));
}
#endif
} // namespace moe_detail
#endif

#ifdef NEMO_EXPAND
void launch_expand(const Expert* experts, const float* latent, float* hidden) {
    NEMO_LAUNCH(moe_detail::expand, dim3(moe_detail::intermediate / 4, 10), 128, experts, latent, hidden);
}
void launch_expand_rows(const Expert* experts, const float* latent, float* hidden,
                        int m, std::size_t stride) {
    NEMO_LAUNCH(moe_detail::expand_rows, dim3(moe_detail::intermediate / 4, 10, m), 128,
                experts, latent, hidden, stride);
}
#endif
#ifdef NEMO_PROJECT
void launch_project(const Expert* experts, const float* hidden, float* combined) {
    NEMO_LAUNCH(moe_detail::project, 768, 320, experts, hidden, combined);
}
void launch_project_rows(const Expert* experts, const float* hidden, float* combined,
                         int m, std::size_t stride) {
    NEMO_LAUNCH(moe_detail::project_rows, dim3(768, 1, m), 320, experts, hidden, combined, stride);
}
#endif
inline void launch_moe_rows(const Expert* experts, const float* latent, float* hidden,
                            float* combined, int m, std::size_t stride_bytes) {
    launch_expand_rows(experts, latent, hidden, m, stride_bytes);
    launch_project_rows(experts, hidden, combined, m, stride_bytes);
}
inline void launch_moe(const Expert* experts, const float* latent, float* hidden, float* combined) {
    launch_expand(experts,latent,hidden);
    launch_project(experts,hidden,combined);
}

} // namespace nemo::gpu
