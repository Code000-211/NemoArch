#pragma once
#include <hip/hip_runtime.h>
#include "../../libr4d/r4d_ar_seq.h"

namespace nemo::gpu {

// One zero-initialized hipDeviceMallocFinegrained allocation per rank, accessible
// from both GPUs. Never reset between replays or share across concurrent chains.
struct Inbox {
    static constexpr unsigned capacity = 3;
    unsigned flags[3 * capacity];  // ready flags, then push checks for each slot
    unsigned counters[2 * capacity];  // per-block sequences and launch parity
    int4 data[2][3840 / 4];
};

// Both ranks must submit the same serialized launches before waiting. Use
// 256 threads and matching grids small enough to co-reside on both GPUs.
// Each block owns n aligned floats of x. Advance parity even for idle blocks:
// a one-block launch can reuse the entire payload after a striped launch.
__device__ __forceinline__ void exchange(float* x, int n, Inbox* local, Inbox* remote) {
    constexpr unsigned cap = Inbox::capacity;
    const unsigned b = blockIdx.x;
    __shared__ unsigned seq, slot;
    r4d_ar_seq_take(local->counters, cap, seq, slot);
    const unsigned s = seq, p = slot;
    const int tid = threadIdx.x, nt = blockDim.x, words = n / 4;
    auto* v = reinterpret_cast<int4*>(x);
    const int first = b * words + tid, end = (b + 1) * words;
    unsigned hash = 0;
    for (int k = first; k < end; k += nt) {
        const int4 a = v[k];
        remote->data[p][k] = a;
        hash += r4d_archk_u4(a, 4u * k);
    }
    // r4d_ar_oneshot_2rank_exact: drain=1, acq=0 on fine-grained memory.
    r4d_archk_put(hash, remote->flags, cap, p, b, s);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(remote->flags + b, s, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        unsigned long long spins = 0;
        while (r4d_ar_seq_behind(__hip_atomic_load(local->flags + b, __ATOMIC_ACQUIRE,
                                                   __HIP_MEMORY_SCOPE_SYSTEM), s)) {
            if (++spins > 4000000000ULL) __builtin_trap();
        }
    }
    __syncthreads();
    // PCIe payload can trail its flag. Verify before modifying x.
    r4d_archk_wait(local->flags, cap, p, b, s, [&](unsigned& h) {
        for (int k = first; k < end; k += nt)
            h += r4d_archk_u4(local->data[p][k], 4u * k);
    });
    for (int k = first; k < end; k += nt) {
        const int4 b = local->data[p][k];
        x[4*k]     += __int_as_float(b.x);
        x[4*k + 1] += __int_as_float(b.y);
        x[4*k + 2] += __int_as_float(b.z);
        x[4*k + 3] += __int_as_float(b.w);
    }
}

} // namespace nemo::gpu
