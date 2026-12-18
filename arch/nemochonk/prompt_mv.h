#pragma once

namespace nemo::gpu {
// Full 16-token Scratch slabs only. A 256-thread block covers the same eight
// output channels as verify_mv. Each half handles eight tokens, trading a
// second read of the weights for half as many activation loads while keeping
// just 16 independent accumulators per lane.
template<int K,bool Activate=false>
__device__ void prompt_mv(const U* a,const float* x,float* y) {
    static_assert(sizeof(Scratch)%16==0 && K%128==0);
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    int wave=threadIdx.x/32,lane=threadIdx.x%32;
    int r=blockIdx.x*8+wave%4,first=(wave/4)*8;
    float sums[2][8]={};
    #pragma unroll 1
    for(int tile=0;tile<K/128;++tile) {
        int j=tile*32+lane;
        auto w=reinterpret_cast<const ushort4*>(a+size_t(r)*K)[j];
        auto u=reinterpret_cast<const ushort4*>(a+size_t(r+4)*K)[j];
        float a0=bf(w.x),a1=bf(w.y),a2=bf(w.z),a3=bf(w.w);
        float b0=bf(u.x),b1=bf(u.y),b2=bf(u.z),b3=bf(u.w);
        // Match verify_tile_rows' four-term expression and K accumulation
        // order for each output; share only the input vector across dots.
        #pragma unroll
        for(int t=0;t<8;++t) {
            float4 v=reinterpret_cast<const float4*>(x+(first+t)*stride)[j];
            sums[0][t]+=a0*v.x+a1*v.y+a2*v.z+a3*v.w;
            sums[1][t]+=b0*v.x+b1*v.y+b2*v.z+b3*v.w;
        }
    }
    #pragma unroll
    for(int h=0;h<2;++h) {
        #pragma unroll
        for(int t=0;t<8;++t) {
            float sum=wave_sum32(sums[h][t]);
            if(!lane) {
                if constexpr(Activate) { float v=16.f*tanhf(fmaxf(sum,0.f)/16.f); sum=v*v; }
                y[(first+t)*stride+r+4*h]=sum;
            }
        }
    }
}
template<int K,bool Activate,int R,int T>
__device__ __forceinline__ void prompt_block(const U* a,const float* x,float* y,int block) {
    constexpr int stride=sizeof(Scratch)/sizeof(float);
    static_assert(R*T==16 && 8%R==0);
    int wave=threadIdx.x/32,lane=threadIdx.x%32;
    int r=block*8+wave%(8/R), first=(wave/(8/R))*T;
    float sums[R][T]={};
    #pragma unroll 1
    for(int tile=0;tile<K/128;++tile) {
        int j=tile*32+lane;
        float4 v[T];
        #pragma unroll
        for(int t=0;t<T;++t) v[t]=reinterpret_cast<const float4*>(x+(first+t)*stride)[j];
        #pragma unroll
        for(int h=0;h<R;++h) {
            auto w=reinterpret_cast<const ushort4*>(a+size_t(r+h*(8/R))*K)[j];
            float a0=bf(w.x),a1=bf(w.y),a2=bf(w.z),a3=bf(w.w);
            #pragma unroll
            for(int t=0;t<T;++t) sums[h][t]+=a0*v[t].x+a1*v[t].y+a2*v[t].z+a3*v[t].w;
        }
    }
    #pragma unroll
    for(int h=0;h<R;++h) {
        #pragma unroll
        for(int t=0;t<T;++t) {
            float sum=wave_sum32(sums[h][t]);
            if(!lane) {
                if constexpr(Activate) { float v=16.f*tanhf(fmaxf(sum,0.f)/16.f); sum=v*v; }
                y[(first+t)*stride+r+h*(8/R)]=sum;
            }
        }
    }
}
template<int K,bool Activate,int R,int T>
__device__ void prompt_tile(const U* a,const float* x,float* y) {
    prompt_block<K,Activate,R,T>(a,x,y,blockIdx.x);
}
} // namespace nemo::gpu
