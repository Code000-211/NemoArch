#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include "nemo_chain.h"

namespace nemo::gpu {
namespace gdp_detail {
#ifdef NEMO_TP2
constexpr int H = 12;
#else
constexpr int H = 24;
#endif
constexpr int K = 128, V = 64, N = 3;
constexpr int Q = H*K, Keys = H*N*K, Values = H*N*V, Channels = Q+Keys+Values;
struct State {
    float matrix[H*V*K];
    float history[3][Channels]; // time-major for coalesced convolution
    float x[Channels]; // convolved q, k, v
    float alpha[H], beta[H*N];
};

template<int Width>
__device__ inline float sum(float x) {
    #pragma unroll
    for (int d = Width/2; d; d >>= 1) x += __shfl_xor(x, d, Width);
    return x;
}

__device__ inline float silu(float x) { return x / (1.f + expf(-x)); }

// One wave32 per vector. The last three waves prepare the scalar gates.
static __device__ void prepare(State* s, const State* src, const float* q, const float* k, const float* v,
        const float* beta, const float* decay, const uint16_t* qc, const uint16_t* kc,
        const uint16_t* vc, const uint16_t* log_a, const uint16_t* bias) {
    int w = blockIdx.x, lane = threadIdx.x;
    constexpr int nv = H*(1+N);
    if (w >= nv + H*N) {
        int i = (w - nv - H*N)*32 + lane;
        if (i < H*N) s->beta[i] = 1.f / (1.f + expf(-beta[i]));
        if (i < H) {
            float dt = decay[i] + bf(bias[i]);
            float sp = dt > 20.f ? dt : log1pf(expf(dt));
            s->alpha[i] = expf(-expf(bf(log_a[i])) * sp);
        }
        return;
    }
    bool value = w >= nv;
    int offset = value ? Q+Keys : w < H ? 0 : Q;
    int start = value ? (w-nv)*V : w*K-offset;
    const float* input = value ? v : w < H ? q : k;
    const uint16_t* kernel = value ? vc : w < H ? qc : kc;
    float z[4], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (value && j >= 2) break;
        int i = start + lane + j*32, c = offset+i;
        float a = src ? src->history[0][c] : 0.f;
        float b = src ? src->history[1][c] : 0.f;
        float d = src ? src->history[2][c] : 0.f;
        float x = input[i];
        s->history[0][c] = b;
        s->history[1][c] = d;
        s->history[2][c] = x;
        const uint16_t* f = kernel + 4*i;
        z[j] = silu(a*bf(f[0]) + b*bf(f[1]) + d*bf(f[2]) + x*bf(f[3]));
        if (value) s->x[c] = z[j];
        else ss += z[j]*z[j];
    }
    if (!value) {
        float scale = rsqrtf(sum<32>(ss) + 1e-6f);
        if (w < H) scale *= rsqrtf(float(K));
        #pragma unroll
        for (int j = 0; j < 4; ++j) s->x[w*K + lane + j*32] = z[j]*scale;
    }
}

// Eight lanes share a row, keeping it in registers across all three updates.
static __device__ void recur(State* s, const State* src, const float* gate, float* out) {
    constexpr int L = 8, D = K/L;
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    int row = t/L, lane = t%L, h = row/V;
    int base = row*K + lane;
    float* m = s->matrix + base;
    float x[D];
    #pragma unroll
    for (int i = 0; i < D; ++i) x[i] = (src ? src->matrix[base+i*L] : 0.f)*s->alpha[h];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        int u = h*N+j;
        const float* key = s->x + Q + u*K + lane;
        float pred = 0.f;
        #pragma unroll
        for (int i = 0; i < D; ++i) pred += x[i]*key[i*L];
        float delta = s->beta[u]*(s->x[Q+Keys+u*V+row%V] - sum<L>(pred));
        #pragma unroll
        for (int i = 0; i < D; ++i) x[i] += delta*key[i*L];
    }
    float y = 0.f;
    #pragma unroll
    for (int i = 0; i < D; ++i) {
        m[i*L] = x[i];
        y += x[i]*s->x[h*K + lane + i*L];
    }
    y = sum<L>(y);
    if (!lane) out[row] = y*silu(gate[row]);
}

static __device__ void normalize(float* out, const uint16_t* norm) {
    int i = blockIdx.x*V + threadIdx.x;
    float a = out[i], b = out[i+32];
    float inv = rsqrtf(sum<32>(a*a+b*b)/V + 1e-5f);
    out[i] = a*(inv*bf(norm[i]));
    out[i+32] = b*(inv*bf(norm[i+32]));
}
#ifdef NEMO_AQL
static __device__ void recur_norm(State* s,const State* src,const float* gate,float* out,const uint16_t* norm) {
    recur(s,src,gate,out);
    __syncthreads();
    if(threadIdx.x<32) normalize(out,norm);
}
#endif

// Decode updates in place; verification writes a complete successor from src.
inline void advance(State* s, const State* src, const float* q, const float* k, const float* v,
        const float* beta, const float* decay, const float* gate, const uint16_t* qc,
        const uint16_t* kc, const uint16_t* vc, const uint16_t* log_a,
        const uint16_t* bias, const uint16_t* norm, float* out) {
    NEMO_LAUNCH(gdp_detail::prepare, H*(1+2*N)+(H*N+31)/32, 32, s,src,q,k,v,beta,decay,qc,kc,vc,log_a,bias);
    check(hipGetLastError());
#ifdef NEMO_AQL
    NEMO_LAUNCH(gdp_detail::recur_norm,H,V*8,s,src,gate,out,norm);
#else
    NEMO_LAUNCH(gdp_detail::recur, H*V*8/128, 128, s,src,gate,out);
    check(hipGetLastError());
    NEMO_LAUNCH(gdp_detail::normalize, H, 32, out,norm);
#endif
    check(hipGetLastError());
}

} // namespace gdp_detail

// One initially null state per sequence and layer; release with hipFree.
inline void run_gdp(void*& state, const float* q, const float* k, const float* v,
        const float* beta, const float* decay, const float* gate, const uint16_t* qc,
        const uint16_t* kc, const uint16_t* vc, const uint16_t* log_a,
        const uint16_t* bias, const uint16_t* norm, float* out) {
    using namespace gdp_detail;
    auto* src = static_cast<const State*>(state);
    if (!state) check(hipMalloc(&state, sizeof(State)));
    advance(static_cast<State*>(state), src, q,k,v,beta,decay,gate,qc,kc,vc,log_a,bias,norm,out);
}

// Pass null previous for row zero and a distinct temporary per row. Commit
// by swapping state with the last accepted temporary; rejection needs no replay.
inline void run_gdp_verify(void*& state, const float* q, const float* k, const float* v,
        const float* beta, const float* decay, const float* gate, const uint16_t* qc,
        const uint16_t* kc, const uint16_t* vc, const uint16_t* log_a,
        const uint16_t* bias, const uint16_t* norm, float* out,
        void* previous, void*& temporary) {
    using namespace gdp_detail;
    if (!temporary) check(hipMalloc(&temporary, sizeof(State)));
    auto* src = static_cast<const State*>(previous ? previous : state);
    advance(static_cast<State*>(temporary), src, q,k,v,beta,decay,gate,qc,kc,vc,log_a,bias,norm,out);
}
} // namespace nemo::gpu
