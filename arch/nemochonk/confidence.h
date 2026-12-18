#pragma once
// Included after verify.h in the TP2 AQL path.
namespace nemo::gpu {
namespace confidence_detail {
// mass = sum(exp(logit - peak)). IDs up to 262143 are exact in FP32.
struct Summary { float peak, id, mass; };

__device__ __forceinline__ Summary merge(Summary a,Summary b) {
    if(b.peak>a.peak || (b.peak==a.peak && b.id<a.id)) {
        Summary tmp=a; a=b; b=tmp;
    }
    a.mass+=b.mass*(b.peak==a.peak ? 1.f : expf(b.peak-a.peak));
    return a;
}

template<int N>
__device__ __forceinline__ void reduce(Summary* parts) {
    int t=threadIdx.x;
    for(int s=N/2;s;s/=2) {
        __syncthreads();
        if(t<s) parts[t]=merge(parts[t],parts[t+s]);
    }
}

__device__ void confidence_local(const float* logits,float* scores,int rank,int rows,const int* map) {
    __shared__ Summary parts[256];
    int t=threadIdx.x, first=blockIdx.x*1024+t;
    float x[4],peak=-INFINITY;
    int id=first;
    #pragma unroll
    for(int k=0;k<4;k++) {
        int j=first+256*k;
        float v=logits[j];
        x[k]=isfinite(v) ? v : INFINITY; // match greedy_local
        if(x[k]>peak) { peak=x[k]; id=j; }
    }
    float mass=0;
    #pragma unroll
    for(int k=0;k<4;k++) mass+=x[k]==peak ? 1.f : expf(x[k]-peak);
    parts[t]={peak,float(map?map[id]:id+rows*rank),mass};
    reduce<256>(parts);
    if(!t) {
        int j=3*blockIdx.x;
        scores[j]=parts[0].peak;
        scores[j+1]=parts[0].id;
        scores[j+2]=parts[0].mass;
    }
}

__device__ void exchange_confidence_global(const float* scores,int rank,Inbox* local,Inbox* remote,float* peer,int blocks) {
    __shared__ Summary parts[128];
    int t=threadIdx.x;
    if(t<128) parts[t]=t<blocks?Summary{scores[3*t],scores[3*t+1],scores[3*t+2]}:Summary{-INFINITY,262144.f,0.f};
    reduce<128>(parts);
    // exchange adds aligned float4s, so give each rank a separate slot.
    if(!t) {
        for(int j=0;j<8;j++) peer[j]=0;
        peer[4*rank]=parts[0].peak;
        peer[4*rank+1]=parts[0].id;
        peer[4*rank+2]=parts[0].mass;
    }
    __syncthreads();
    exchange(peer,8,local,remote);
    __syncthreads();
    if(!t) {
        Summary result=merge({peer[0],peer[1],peer[2]},{peer[4],peer[5],peer[6]});
        peer[0]=isfinite(result.peak) ? 1.f/result.mass : 0.f;
        peer[1]=result.id;
    }
}
} // namespace confidence_detail

inline void launch_confidence(Scratch* b,int i,Inbox* local,Inbox* remote,int rows,const int* map) {
    NEMO_LAUNCH(confidence_detail::confidence_local,rows/1024,256,b->logits,b->scores,i,rows,map);
    NEMO_LAUNCH(confidence_detail::exchange_confidence_global,1,256,b->scores,i,local,remote,b->peer,rows/1024);
}
} // namespace nemo::gpu
