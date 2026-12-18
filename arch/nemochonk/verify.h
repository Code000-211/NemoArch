#pragma once
namespace nemo::gpu {
// Each convolution channel and matrix element has one thread owner across
// time. Preserve every prefix for commit, without a dispatch per position.
struct VerifyStates {
    gdp_detail::State* base;
    gdp_detail::State* next[16];
    // Constant indices avoid materializing a dynamically indexed private array.
    __device__ gdp_detail::State* prefix(int t) const {
        auto* p=next[0];
        #pragma unroll
        for(int i=1;i<16;++i) if(t==i) p=next[i];
        return p;
    }
};
__device__ void prompt_commit(Scratch* original,const Scratch* rows,int m) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<D) original->target[j]=rows[m-1].x[j];
}
__device__ void verify_prepare(Scratch* rows,int m,VerifyStates states,const U* qc,const U* kc,
                               const U* vc,const U* log_a,const U* bias) {
    auto* src=states.base;
    for(int t=0;t<m;t++) {
        auto z=rows[t].packed_gdp;
        auto* dst=states.prefix(t);
        gdp_detail::prepare(dst,src,z,z+1536,z+6144,z+8448,z+8484,qc,kc,vc,log_a,bias);
        src=dst;
    }
}
__device__ void verify_recur(Scratch* rows,int m,VerifyStates states,const U* norm) {
    auto* src=states.base;
    for(int t=0;t<m;t++) {
        auto* dst=states.prefix(t);
        gdp_detail::recur_norm(dst,src,rows[t].packed_gdp+8496,rows[t].mix,norm);
        src=dst;
    }
}
// Record only the scalar innovations in the snapshot matrix workspace.
// Keep the anchor untouched until the global greedy decision is available.
__device__ void record_gdp(Scratch* rows,int m,VerifyStates states,const U* norm) {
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
            if(!lane) s->matrix[u*V+row%V]=delta;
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
}
__device__ void replay_gdp(Scratch* b,const Scratch* rows,int m,VerifyStates states) {
    using namespace gdp_detail;
    int used=1;
    while(used<m && rows[used-1].peer[1]==b->verify_input[2*used]) ++used;
    int layer=blockIdx.y, j=blockIdx.x*blockDim.x+threadIdx.x;
    if(!layer && j<2*m) b->peer[j]=rows[j/2].peer[j%2];
    if(!layer && j<m-1) b->peer[2*m+j]=float(b->verify_input[2*j+2]);
    auto* a=states.base+layer;
    if(j<3*Channels) a->history[j/Channels][j%Channels]=states.prefix(used-1)[layer].history[j/Channels][j%Channels];
    int h=j/(V*K), v=(j/K)%V;
    float x=a->matrix[j];
    for(int t=0;t<used;t++) {
        auto* s=states.prefix(t)+layer;
        x*=s->alpha[h];
        #pragma unroll
        for(int k=0;k<N;k++) x+=s->matrix[(h*N+k)*V+v]*s->x[Q+(h*N+k)*K+j%K];
    }
    a->matrix[j]=x;
}
// A separate inbox per token keeps sequence counters and ping-pong payloads
// independent; grid.x remains the peer stripe count for exchange().
__device__ void verify_write(Scratch* rows,Inbox* local,Inbox* remote,const U* ret,const U* gain) {
    int t=blockIdx.y;
    exchange_write(rows[t].y,local+t,remote+t,rows[t].streams,ret,gain);
}
__device__ void verify_latent(Scratch* rows,Inbox* local,Inbox* remote,const U* gain) {
    int t=blockIdx.y;
    exchange_latent(rows[t].arms,local+t,remote+t,gain,rows[t].latent);
}
// Concurrent output rows reuse each 4-wide BF16 load across all active tokens.
// Stride is between identical fields of elements of one Scratch array.
template<int K,bool Activate,int M>
__device__ __forceinline__ void verify_tile_rows(const U* a,const float* x,float* y,int m,int block) {
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    static_assert(sizeof(Scratch)%16==0 && K%128==0);
    int r=block*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sums[M]={};
    // Keep wider tiles to one K step's worth of live vector loads.
#if defined(NEMO_VERIFY_FULL)
    constexpr int unroll_k=M<=4?(K==6144?24:K/128):1;
#elif defined(NEMO_VERIFY_W4)
    constexpr int unroll_k=M==2?8:M<=4?6:1;
#else
#ifndef NEMO_VERIFY_UNROLL
#define NEMO_VERIFY_UNROLL 6
#endif
    constexpr int unroll_k=M<=4?NEMO_VERIFY_UNROLL:M<=6?4:1;
#endif
    #pragma unroll unroll_k
    for(int tile=0;tile<K/128;++tile) {
        int j=tile*32+lane;
#ifdef NEMO_VERIFY_STREAM
        auto raw=__builtin_nontemporal_load(reinterpret_cast<const unsigned long long*>(a+r*K)+j);
        ushort4 w=__builtin_bit_cast(ushort4,raw);
#else
        ushort4 w=reinterpret_cast<const ushort4*>(a+r*K)[j];
#endif
        float a0=bf(w.x),a1=bf(w.y),a2=bf(w.z),a3=bf(w.w);
        #pragma unroll
        for(int t=0;t<M;t++) if(t<m) {
            float4 v=reinterpret_cast<const float4*>(x+t*stride)[j];
            sums[t]+=a0*v.x+a1*v.y+a2*v.z+a3*v.w;
        }
    }
    #pragma unroll
    for(int t=0;t<M;t++) if(t<m) {
        float sum=wave_sum32(sums[t]);
        if(!lane) {
            if constexpr(Activate) { float v=16.f*tanhf(fmaxf(sum,0.f)/16.f); sum=v*v; }
            y[t*stride+r]=sum;
        }
    }
}
template<int K,bool Activate=false>
__device__ void verify_tile(const U* a,const float* x,float* y,int m,int block) {
    // Full-width paths fold away every token predicate in the K loop.
    if(m<=4) verify_tile_rows<K,Activate,4>(a,x,y,m,block);
    else if(m==8) verify_tile_rows<K,Activate,8>(a,x,y,8,block);
    else if(m==16) verify_tile_rows<K,Activate,16>(a,x,y,16,block);
    else verify_tile_rows<K,Activate,16>(a,x,y,m,block);
}
template<int K,bool Activate=false>
__device__ void verify_mv(const U* a,const float* x,float* y,int m) {
    verify_tile<K,Activate>(a,x,y,m,blockIdx.x);
}
// Dispatch the exact span at tape capture. Keep large-window register pressure
// out of the hot neural drafter projections.
template<int K,bool Activate,int M,int Waves=8>
__device__ void verify_exact(const U* a,const float* x,float* y) {
    int base=blockIdx.x*Waves;
    if constexpr(Waves==8) verify_tile_rows<K,Activate,M>(a,x,y,M,blockIdx.x);
    else verify_tile_rows<K,Activate,M>(a+size_t(base)*K,x,y+base,M,0);
}
// Larger activation slabs are not needed for the LM head. Each wave computes
// one exact vocabulary row and retains the original dot-product ordering.
template<int M,int Uroll>
__device__ void verify_head(const U* a,Scratch* rows) {
    int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sum[M]={};
    #pragma unroll Uroll
    for(int k=0;k<D/128;k++) {
        int j=k*32+lane;
        auto w=reinterpret_cast<const ushort4*>(a+r*D)[j];
        float a0=bf(w.x),a1=bf(w.y),a2=bf(w.z),a3=bf(w.w);
        #pragma unroll
        for(int t=0;t<M;t++) {
            auto v=reinterpret_cast<const float4*>(rows[t].x)[j];
            sum[t]+=a0*v.x+a1*v.y+a2*v.z+a3*v.w;
        }
    }
    #pragma unroll
    for(int t=0;t<M;t++) {
        float score=wave_sum32(sum[t]);
        if(!lane) rows[t].logits[r]=score;
    }
}
// Two output rows per wave: reuse all M activation loads without changing
// the reduction tree. Issue the second row in the same eight-row slab.
template<int K,bool Activate,int M>
__device__ void verify_pair(const U* a,const float* x,float* y) {
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    float sums[2][M]={};
    #pragma unroll 3
    for(int tile=0;tile<K/128;++tile) {
        int j=tile*32+lane;
        float4 v[M];
        #pragma unroll
        for(int t=0;t<M;++t) v[t]=reinterpret_cast<const float4*>(x+t*stride)[j];
        #pragma unroll
        for(int h=0;h<2;++h) {
            ushort4 w=reinterpret_cast<const ushort4*>(a+(r+4*h)*K)[j];
            float a0=bf(w.x),a1=bf(w.y),a2=bf(w.z),a3=bf(w.w);
            #pragma unroll
            for(int t=0;t<M;t++) sums[h][t]+=a0*v[t].x+a1*v[t].y+a2*v[t].z+a3*v[t].w;
        }
    }
    #pragma unroll
    for(int h=0;h<2;h++) {
        #pragma unroll
        for(int t=0;t<M;t++) {
            float sum=wave_sum32(sums[h][t]);
            if(!lane) {
                if constexpr(Activate) { float v=16.f*tanhf(fmaxf(sum,0.f)/16.f); sum=v*v; }
                y[t*stride+r+4*h]=sum;
            }
        }
    }
}
template<int K,bool Activate=false>
inline void launch_verify(int blocks,const U* a,const float* x,float* y,int m) {
    if(m==16 && std::getenv("NEMO_PROMPT_MV")) {
        const int shape=std::atoi(std::getenv("NEMO_PROMPT_MV"));
        if(shape==4) NEMO_LAUNCH((prompt_tile<K,Activate,4,4>),blocks,256,a,x,y);
        else if(shape==8) NEMO_LAUNCH((prompt_tile<K,Activate,8,2>),blocks,256,a,x,y);
        else NEMO_LAUNCH((prompt_mv<K,Activate>),blocks,256,a,x,y);
        return;
    }
    if(m<=4 && std::getenv("NEMO_VERIFY_PAIR")) {
        if(m==2) NEMO_LAUNCH((verify_pair<K,Activate,2>),blocks,128,a,x,y);
        else if(m==3) NEMO_LAUNCH((verify_pair<K,Activate,3>),blocks,128,a,x,y);
        else NEMO_LAUNCH((verify_pair<K,Activate,4>),blocks,128,a,x,y);
        return;
    }
#ifdef NEMO_VERIFY_W4
    if(m==2) NEMO_LAUNCH((verify_exact<K,Activate,2,4>),2*blocks,128,a,x,y);
    else if(m==3) NEMO_LAUNCH((verify_exact<K,Activate,3,4>),2*blocks,128,a,x,y);
    else if(m==4) NEMO_LAUNCH((verify_exact<K,Activate,4,4>),2*blocks,128,a,x,y);
#else
    if(m==2) NEMO_LAUNCH((verify_exact<K,Activate,2>),blocks,256,a,x,y);
    else if(m==3) NEMO_LAUNCH((verify_exact<K,Activate,3>),blocks,256,a,x,y);
    else if(m==4) NEMO_LAUNCH((verify_exact<K,Activate,4>),blocks,256,a,x,y);
#endif
    else if(m==5) NEMO_LAUNCH((verify_exact<K,Activate,5>),blocks,256,a,x,y);
    else if(m==6) NEMO_LAUNCH((verify_exact<K,Activate,6>),blocks,256,a,x,y);
    else NEMO_LAUNCH((verify_mv<K,Activate>),blocks,256,a,x,y,m);
}
// All three inputs are live before this launch. Route from the pre-attention
// shortcut while the other CTAs finish the shared expert's down projection.
template<int K,int M>
__device__ __forceinline__ void shared_tile(const U* a,const float* x,float* y,int m,int block) {
    if constexpr(M==16) prompt_block<K,false,8,2>(a,x,y,block);
    else if constexpr(M) verify_tile_rows<K,false,M>(a,x,y,M,block);
    else verify_tile<K>(a,x,y,m,block);
}
template<int M>
__device__ void verify_shared(Scratch* rows,int m,const U* w2,const U* gate,const U* down) {
    int block=blockIdx.x;
    if(block<D/8) shared_tile<2048,M>(w2,rows->hidden,rows->arms,m,block);
    else if(block<(D+512)/8) shared_tile<D,M>(gate,rows->routed,rows->scores,m,block-D/8);
    else shared_tile<D,M>(down,rows->routed,rows->latent,m,block-(D+512)/8);
}
inline void launch_shared(Scratch* rows,int m,const U* w2,const U* gate,const U* down) {
    constexpr int blocks=(D+512+768)/8;
    if(m==2) NEMO_LAUNCH(verify_shared<2>,blocks,256,rows,m,w2,gate,down);
    else if(m==3) NEMO_LAUNCH(verify_shared<3>,blocks,256,rows,m,w2,gate,down);
    else if(m==4) NEMO_LAUNCH(verify_shared<4>,blocks,256,rows,m,w2,gate,down);
    else if(m==5) NEMO_LAUNCH(verify_shared<5>,blocks,256,rows,m,w2,gate,down);
    else if(m==6) NEMO_LAUNCH(verify_shared<6>,blocks,256,rows,m,w2,gate,down);
    else if(m==16 && std::getenv("NEMO_SHARED8")) NEMO_LAUNCH(verify_shared<16>,blocks,256,rows,m,w2,gate,down);
    else NEMO_LAUNCH(verify_shared<0>,blocks,256,rows,m,w2,gate,down);
}
// Issue the independent gate and down projection in the same grid as the
// attention exchange. Exactly three CTAs per token touch the peer sequence.
template<int M>
__device__ void verify_overlap(Scratch* rows,Inbox* local,Inbox* remote,const U* ret,const U* gain,
                               const U* gate,const U* down) {
    if(blockIdx.x<3) {
        int t=blockIdx.y;
        exchange_write(rows[t].y,local+t,remote+t,rows[t].streams,ret,gain);
        return;
    }
    int block=(blockIdx.x-3)*M+blockIdx.y;
    if(block<64) shared_tile<D,M>(gate,rows->routed,rows->scores,M,block);
    else if(block<160) shared_tile<D,M>(down,rows->routed,rows->latent,M,block-64);
}
inline void launch_overlap(Scratch* rows,int m,Inbox* local,Inbox* remote,const U* ret,const U* gain,
                           const U* gate,const U* down) {
    dim3 grid(3+(160+m-1)/m,m);
    if(m==2) NEMO_LAUNCH(verify_overlap<2>,grid,256,rows,local,remote,ret,gain,gate,down);
    else if(m==3) NEMO_LAUNCH(verify_overlap<3>,grid,256,rows,local,remote,ret,gain,gate,down);
    else NEMO_LAUNCH(verify_overlap<4>,grid,256,rows,local,remote,ret,gain,gate,down);
}
__device__ void verify_read(Scratch* rows,const U* a,const U* g,const U* b,const U* h) {
    auto& r=rows[blockIdx.y];
    dual_reader(r.streams,a,g,r.x,b,h,r.routed);
}
__device__ void verify_route(Scratch* rows,const float* bias,const Expert* table) {
    auto& r=rows[blockIdx.x];
    wave_route(r.scores,bias,table,r.selected);
}
__device__ void verify_residual(Scratch* rows,const U* ret,const U* gain) {
    auto& r=rows[blockIdx.y];
    write_streams(r.streams,r.y,r.arms,ret,gain);
}
__device__ void verify_embed(Scratch* rows,const U* w,const int* pairs) {
    auto& r=rows[blockIdx.y];
    auto* pair=pairs+2*blockIdx.y;
    if(!blockIdx.x && threadIdx.x<2) r.input[threadIdx.x]=pair[threadIdx.x];
    embed(w,r.streams,pair);
}
// Greedy fixed-depth tape: the next draft consumes the preceding GPU winner.
__device__ void draft_link(Scratch* b,int t) {
    if(threadIdx.x) return;
    int id=int(b->peer[1]);
    if(!t) { b->verify_input[0]=b->input[0]; b->verify_input[1]=b->input[1]+1; }
    b->verify_input[2*t+2]=id;
    b->verify_input[2*t+3]=b->input[1]+2;
    b->input[0]=id;
    ++b->input[1];
}
// All ranks have identical global winners. Commit the winning GDP prefix and
// pack the answers in one chained launch, before returning control to the CPU.
__device__ void verify_commit(Scratch* b,const Scratch* rows,int m,VerifyStates states) {
    int used=1;
    while(used<m && rows[used-1].peer[1]==b->verify_input[2*used]) ++used;
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j<2*m) b->peer[j]=rows[j/2].peer[j%2];
    if(j<m-1) b->peer[2*m+j]=float(b->verify_input[2*j+2]);
    constexpr int words=32*sizeof(gdp_detail::State)/sizeof(int4);
    auto* out=reinterpret_cast<int4*>(states.base);
    auto* source=states.prefix(used-1);
    auto* in=reinterpret_cast<const int4*>(source);
    for(int k=j;k<words;k+=gridDim.x*blockDim.x) out[k]=in[k];
}
}
