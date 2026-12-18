#pragma once
// Included after verify.h in the TP2 verification path.
namespace nemo::gpu {
// Append the whole block first. Each query retains its own causal length;
// the shared cache's speculative suffix is invisible to earlier queries.
__device__ void verify_append(Scratch* rows,float* keys,float* vals,float* index,const U* gain,const U* bias) {
    auto& r=rows[blockIdx.x];
    dsa_detail::append(keys,vals,index,r.k,r.v,r.ik,gain,bias,r.input+1);
}
__device__ void verify_scores(Scratch* rows,const float* keys,int n) {
    auto& r=rows[blockIdx.z];
    dsa_detail::logits(n,nullptr,keys,r.q,r.hidden,r.input+1);
}
__device__ void verify_mix(Scratch* rows,const float* vals,int n) {
    auto& r=rows[blockIdx.z];
    dsa_detail::softmax_mix(n,nullptr,vals,r.hidden,r.mix,r.input+1);
}
inline void verify_dense_dsa(Scratch* rows,int m,void* state,int capacity,int pos,const U* gain,const U* bias) {
    using namespace dsa_detail;
    static_assert(sizeof(Scratch::hidden)>=heads*top*sizeof(float));
    auto* keys=static_cast<float*>(state);
    auto* vals=keys+capacity*dim;
    auto* index=vals+capacity*dim;
    int n=(pos/256+1)*256;
    NEMO_LAUNCH(verify_append,m,256,rows,keys,vals,index,gain,bias);
    NEMO_LAUNCH(verify_scores,dim3(n/8,heads,m),256,rows,keys,n);
    NEMO_LAUNCH(verify_mix,dim3(dim/32,heads,m),256,rows,vals,n);
}
__device__ void verify_winners(Scratch* rows,int rank) {
    auto& r=rows[blockIdx.y];
    greedy_local(r.logits,r.scores,rank);
}
__device__ void verify_global(Scratch* rows,int rank,Inbox* local,Inbox* remote) {
    int t=blockIdx.y;
    auto& r=rows[t];
    exchange_greedy_global(r.scores,rank,local+t,remote+t,r.peer,r.input,r.history);
}
__device__ void verify_dsa_kernel(Scratch* rows,int m,const U* q,const U* k,const U* v,const U* ik) {
    // Eight output channels per block, partitioned as Q 2048, K 256, V 256, index K 128.
    int b=blockIdx.x;
    const U* w=b<256?q:b<288?k:b<320?v:ik;
    float* y=b<256?rows->q:b<288?rows->k:b<320?rows->v:rows->ik;
    int block=b-(b<256?0:b<288?256:b<320?288:320);
    verify_tile<3072>(w,rows->x,y,m,block);
}
inline void verify_dsa_projections(Scratch* rows,int m,const U* q,const U* k,const U* v,const U* ik) {
    NEMO_LAUNCH(verify_dsa_kernel,2688/8,256,rows,m,q,k,v,ik);
}
}
