#pragma once
#include "verify.h"

namespace nemo::gpu {
// After verify_prepare, prompt_commit needs only the final matrix. Unlike
// record_gdp, keep no innovations: every prompt position is accepted.
__device__ void prompt_gdp(Scratch* rows,int m,VerifyStates states,const U* norm) {
    using namespace gdp_detail;
    int h=blockIdx.x, row=h*V+threadIdx.x/8, lane=threadIdx.x%8;
    float x[K/8];
    #pragma unroll
    for(int i=0;i<K/8;i++) x[i]=states.base->matrix[row*K+lane+i*8];
    for(int t=0;t<m;t++) {
        auto* s=states.prefix(t);
        #pragma unroll
        for(int i=0;i<K/8;i++) x[i]*=s->alpha[h];
        #pragma unroll
        for(int j=0;j<N;j++) {
            int u=h*N+j;
            const float* key=s->x+Q+u*K+lane;
            float pred=0;
            #pragma unroll
            for(int i=0;i<K/8;i++) pred+=x[i]*key[i*8];
            float delta=s->beta[u]*(s->x[Q+Keys+u*V+row%V]-gdp_detail::sum<8>(pred));
            #pragma unroll
            for(int i=0;i<K/8;i++) x[i]+=delta*key[i*8];
        }
        float y=0;
        #pragma unroll
        for(int i=0;i<K/8;i++) y+=x[i]*s->x[h*K+lane+i*8];
        y=gdp_detail::sum<8>(y);
        if(!lane) rows[t].mix[row]=y*gdp_detail::silu(rows[t].packed_gdp[8496+row]);
        __syncthreads();
        if(threadIdx.x<32) gdp_detail::normalize(rows[t].mix,norm);
    }
    auto* last=states.prefix(m-1);
    #pragma unroll
    for(int i=0;i<K/8;i++) last->matrix[row*K+lane+i*8]=x[i];
}
} // namespace nemo::gpu
