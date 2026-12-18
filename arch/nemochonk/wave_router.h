#pragma once
// Include after gpu_moe.h. For a standalone CPU check:
// g++ -O2 -std=c++20 -pthread -DNEMO_WAVE_ROUTER_TEST -x c++ wave_router.h
#ifdef NEMO_WAVE_ROUTER_TEST
#include <barrier>
#include <cassert>
#include <cmath>
#include <random>
#include <thread>
namespace nemo::gpu {
struct Expert { int id; float weight; };
thread_local struct Lane { int x; } threadIdx;
std::barrier<> sync_wave(32);
template<class T> T shuffle(T value, int src) {
    static T slots[32];
    slots[threadIdx.x]=value;
    sync_wave.arrive_and_wait();
    T result=slots[src&31];
    sync_wave.arrive_and_wait();
    return result;
}
}
#define __device__
#define __shfl_down(v,d,w) shuffle(v,threadIdx.x+(d))
#define __shfl(v,s,w) shuffle(v,s)
#endif

namespace nemo::gpu {
// One full wave32. Collapse the first four levels of route's 512-way
// tournament in registers. Preserve its left/right operand order even for NaNs.
__device__ void wave_route(const float* logits,const float* bias,const Expert* table,Expert* selected) {
    const int lane=threadIdx.x;
    float scores[16], adjusted[16];
    #pragma unroll
    for(int i=0;i<16;++i) {
        int id=lane+32*i;
        scores[i]=1.f/(1.f+expf(-logits[id]));
        adjusted[i]=scores[i]+bias[id];
    }
    float total=0, weight=0;
    int expert=0;
    #pragma unroll 1
    for(int k=0;k<10;++k) {
        float best[16];
        int ids[16];
        #pragma unroll
        for(int i=0;i<16;++i) {
            best[i]=adjusted[i];
            ids[i]=lane+32*i;
        }
        #pragma unroll
        for(int d=8;d;d/=2) {
            #pragma unroll
            for(int i=0;i<d;++i) {
                int j=i+d;
                if(best[j]>best[i] || (best[j]==best[i] && ids[j]<ids[i])) {
                    best[i]=best[j]; ids[i]=ids[j];
                }
            }
        }
        float value=best[0];
        int id=ids[0];
        #pragma unroll
        for(int d=16;d;d/=2) {
            float other=__shfl_down(value,d,32);
            int peer=__shfl_down(id,d,32);
            if(other>value || (other==value && peer<id)) {
                value=other; id=peer;
            }
        }
        id=__shfl(id,0,32);
        float raw=0;
        #pragma unroll
        for(int i=0;i<16;++i) {
            if(id==lane+32*i) {
                adjusted[i]=-INFINITY;
                raw=scores[i];
            }
        }
        raw=__shfl(raw,id&31,32);
        total+=raw;
        if(lane==k) { expert=id; weight=raw; }
    }
    if(lane<10) {
        Expert e=table[expert];
        e.weight=weight*(3.16f/total);
        selected[lane]=e;
    }
}
}

#ifdef NEMO_WAVE_ROUTER_TEST
#undef __device__
#undef __shfl_down
#undef __shfl
int main() {
    using namespace nemo::gpu;
    std::mt19937 rng(42);
    for(int trial=0;trial<16;++trial) {
        float logits[512],bias[512],scores[512],adjusted[512];
        Expert table[512],selected[10];
        for(int i=0;i<512;++i) {
            table[i]={i,-1};
            logits[i]=trial<3 ? 0.f : float(int(rng()%101)-50)/8;
            bias[i]=trial==0 ? 0.f : trial==1 ? float(i%32==31) :
                    trial==2 ? float(i%17==0) : float(int(rng()%31)-15)/16;
            if(trial==3 && i==96) bias[i]=NAN;
            scores[i]=1.f/(1.f+expf(-logits[i]));
            adjusted[i]=scores[i]+bias[i];
        }
        std::thread lanes[32];
        for(int t=0;t<32;++t) lanes[t]=std::thread([&,t]{
            threadIdx.x=t;
            wave_route(logits,bias,table,selected);
        });
        for(auto& t:lanes) t.join();
        float total=0;
        for(int k=0;k<10;++k) {
            int winner[512];
            for(int i=0;i<512;++i) winner[i]=i;
            for(int d=256;d;d/=2) for(int i=0;i<d;++i) {
                int a=winner[i],b=winner[i+d];
                if(adjusted[b]>adjusted[a] || (adjusted[a]==adjusted[b] && b<a)) winner[i]=b;
            }
            assert(selected[k].id==winner[0]);
            total+=scores[winner[0]];
            adjusted[winner[0]]=-INFINITY;
        }
        for(auto e:selected) assert(e.weight==scores[e.id]*(3.16f/total));
    }
}
#endif
