#pragma once
#include "collective.h"
#include "rad_device.h"
#include "aql.h"
#include "device.h"
extern "C" void rad_dev_chain_infer(int);
namespace nemo::gpu {
inline void rad_check(int result) {
    if(result<0) throw std::runtime_error(std::string("AQL: ")+rad_dev_last_error());
}
struct AqlRank {
    RadStream stream=nullptr;
    Inbox* inbox=nullptr;
    int id=-1;
    rad::RadTape tape=nullptr;
    int key=-1;
    rad::RadTape draft_tape=nullptr;
    int draft_key=-1;
    // Independent lookup slots avoid recapturing the ordinary neural tape
    // when both paths verify the same number of rows in one position bucket.
    // 4 buckets × 7 tape kinds × 16 widths, plus legacy slots. Lazy capture.
    rad::RadTape verify_tapes[32+4*7*16]{};
    int verify_keys[32+4*7*16]{};
    bool resident=false;
    void open(int device) {
        for(auto& k:verify_keys) k=-1;
        id=device;
        rad_check(rad_dev_set(id));
        rad_dev_chain_infer(1);
        rad_check(rad_stream_create(&stream,0));
        if(!rad::aql::chains(stream)) throw std::runtime_error("NemoChonk requires enabled Radiance AQL chains");
        check(hipExtMallocWithFlags(reinterpret_cast<void**>(&inbox),16*sizeof(Inbox),hipDeviceMallocFinegrained));
        check(hipMemset(inbox,0,16*sizeof(Inbox)));
        check(hipDeviceSynchronize());
    }
    ~AqlRank() {
        if(id>=0) rad_dev_set(id);
        if(tape) rad::tape_destroy(tape);
        if(draft_tape) rad::tape_destroy(draft_tape);
        for(auto t:verify_tapes) if(t) rad::tape_destroy(t);
        if(stream) rad_stream_destroy(stream);
        if(inbox && hipFree(inbox)!=hipSuccess) std::fprintf(stderr,"AQL peer buffer release failed\n");
    }
};
// 128 blocks read 1024 contiguous logits each. Keep global IDs exact in FP32.
__device__ void greedy_local(const float* logits,float* winners,int rank) {
    __shared__ float scores[256];
    __shared__ int ids[256];
    int t=threadIdx.x, id=t;
    float best=-INFINITY;
    int begin=blockIdx.x*1024;
    for(int j=begin+t;j<begin+1024;j+=256) {
        float x=logits[j];
        if(!isfinite(x)) x=INFINITY;
        if(x>best){best=x;id=j;}
    }
    scores[t]=best; ids[t]=id;
    for(int s=128;s;s/=2) {
        __syncthreads();
        if(t<s && (scores[t+s]>scores[t] || (scores[t+s]==scores[t] && ids[t+s]<ids[t]))) {
            scores[t]=scores[t+s]; ids[t]=ids[t+s];
        }
    }
    if(!t) {
        winners[2*blockIdx.x]=scores[0];
        winners[2*blockIdx.x+1]=float(ids[0]+131072*rank);
    }
}
__device__ void exchange_greedy_global(const float* winners,int rank,Inbox* local,Inbox* remote,
                                       float* pair,int* input,float* history) {
    __shared__ float2 best[128];
    int t=threadIdx.x;
    if(t<128) best[t]=make_float2(winners[2*t],winners[2*t+1]);
    for(int stride=64;stride;stride/=2) {
        __syncthreads();
        if(t<stride) {
            float2 a=best[t],b=best[t+stride];
            if(b.x>a.x || (b.x==a.x && b.y<a.y)) best[t]=b;
        }
    }
    if(!t) {
        pair[0]=pair[1]=pair[2]=pair[3]=0;
        pair[2*rank]=best[0].x;
        pair[2*rank+1]=best[0].y;
    }
    __syncthreads();
    exchange(pair,4,local,remote);
    __syncthreads();
    if(t) return;
    if(pair[2]>pair[0]) {pair[0]=pair[2]; pair[1]=pair[3];}
    history[2*input[1]]=pair[0];
    history[2*input[1]+1]=pair[1];
    input[0]=int(pair[1]);
    ++input[1];
}
}
