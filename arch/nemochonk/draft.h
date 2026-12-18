#pragma once
// Single-stream MTP primitives, included after fused.h.
namespace nemo::gpu {
// Prompt and bonus catch-up only extend K/V and the sparse index. No query,
// attention output or FFN result from these positions is ever consumed.
__device__ void draft_kv(Scratch* b,const U* k,const U* v,const U* ik) {
    int r=blockIdx.x*8+threadIdx.x/32;
    auto w=r<256?k:r<512?v:ik;
    auto y=r<256?b->k:r<512?b->v:b->ik;
    r%=256;
    float val=fixed_dot<D,24>(w,b->x,r);
    if(threadIdx.x%32==0) y[r]=val;
}
__device__ void draft_inputs(const U* embeddings,const int* input,const float* target,
                             const U* norm_e,const U* norm_h,float* concat) {
    if(blockIdx.x==0) {
        const U* row=embeddings+input[0]*D;
        for(int j=threadIdx.x;j<D;j+=256) concat[j]=bf(row[j]);
        normalize(concat,nullptr,norm_e,nullptr,concat,D);
    } else normalize(target,nullptr,norm_h,nullptr,concat+D,D);
}
// Prompt row t consumes embedding t and target t-1. The preceding block's
// last target remains in the persistent scratch until all rows have read it.
__device__ void prompt_inputs(Scratch* rows,const Scratch* prev,const U* embeddings,const U* e,const U* h) {
    int t=blockIdx.y;
    // Position zero has no shifted cache entry. Supply a defined dummy
    // activation for its independent projection and discard it at append.
    draft_inputs(embeddings,rows[t].input,t?rows[t-1].x:(rows[t].input[1]?prev->target:rows[t].x),e,h,rows[t].draft);
}
__device__ void prompt_norm(Scratch* rows,const U* gain) {
    auto& r=rows[blockIdx.x];
    normalize(r.residual,nullptr,gain,nullptr,r.target,D);
}
__device__ void prompt_kv(Scratch* rows,const U* k,const U* v,const U* ik) {
    auto& s=rows[blockIdx.y];
    int r=blockIdx.x*8+threadIdx.x/32;
    auto w=r<256?k:r<512?v:ik;
    auto y=r<256?s.k:r<512?s.v:s.ik;
    float val=fixed_dot<D,24>(w,s.target,r%256);
    if(threadIdx.x%32==0) y[r%256]=val;
}
__device__ void prompt_append(Scratch* rows,float* keys,float* vals,float* index,const U* gain,const U* bias) {
    auto& r=rows[blockIdx.x];
    int pos=r.input[1]-1;
    if(pos<0) return;
    dsa_detail::append(keys,vals,index,r.k,r.v,r.ik,gain,bias,&pos);
}
__device__ void draft_pre_norm(const float* residual,const U* attn,const U* shortcut,
                               float* x,float* routed) {
    normalize(residual,nullptr,blockIdx.x?shortcut:attn,nullptr,blockIdx.x?routed:x,D);
}
// One CTA owns the full attention reduction and the following RMS tree.
__device__ void draft_attention(float* y,Inbox* local,Inbox* remote,float* residual,
                                const U* gain,float* x) {
    exchange(y,D,local,remote);
    __syncthreads();
    for(int j=threadIdx.x;j<D;j+=256) residual[j]+=y[j];
    normalize(residual,nullptr,gain,nullptr,x,D);
}
__device__ void draft_output(const float* residual,const float* routed,const float* shared,
                             const U* gain,float* x) {
    for(int j=threadIdx.x;j<D;j+=256) x[j]=residual[j]+(routed[j]+shared[j]);
    normalize(x,nullptr,gain,nullptr,x,D);
}
} // namespace nemo::gpu
