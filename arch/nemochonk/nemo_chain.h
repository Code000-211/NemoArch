#pragma once
#include <hip/hip_runtime.h>
#ifdef NEMO_AQL
#include "r4d_chain.h"
#endif
namespace nemo::gpu {
#ifdef NEMO_AQL
inline thread_local hipStream_t queue=nullptr;
void check(hipError_t);
template<auto Fn, class... A>
__global__ void r4dchain_nemo(A... args) {
    r4d_chain_wait();
    Fn(args...);
    r4d_chain_done();
}
#define NEMO_LAUNCH(fn,g,b,...) do { \
    ::nemo::gpu::r4dchain_nemo<fn><<<g,b,0,::nemo::gpu::queue>>>(__VA_ARGS__); \
    ::nemo::gpu::check(hipGetLastError()); \
} while(false)
#else
template<auto Fn, class... A>
__global__ void plain_nemo(A... args) { Fn(args...); }
#define NEMO_LAUNCH(fn,g,b,...) ::nemo::gpu::plain_nemo<fn><<<g,b>>>(__VA_ARGS__)
#endif
}
