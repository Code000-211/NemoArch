#pragma once
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <bit>
#include <cmath>
#include <cstring>
namespace nemo::gpu {
constexpr size_t vocab_shard=131072, head_cols=3072;
constexpr size_t head_bytes=vocab_shard*head_cols;
// Format: signed row-major bytes followed by a contiguous FP32 scale vector.
inline void pack_head(const uint8_t* src,uint8_t* dst,size_t rows) {
    for(size_t r=0;r<rows;++r) {
        float row[head_cols];
        float peak=0;
        for(size_t c=0;c<head_cols;++c) {
            uint16_t bits;
            std::memcpy(&bits,src+2*(r*head_cols+c),2);
            float v=std::bit_cast<float>(uint32_t(bits)<<16);
            if(!std::isfinite(v)) throw std::runtime_error("nonfinite LM head");
            row[c]=v;
            peak=std::max(peak,std::abs(v));
        }
        float scale=peak==0?1.f:peak/127.f;
        if(scale==0) throw std::runtime_error("LM scale underflow");
        std::memcpy(dst+rows*head_cols+r*sizeof(float),&scale,sizeof(scale));
        for(size_t c=0;c<head_cols;++c) {
            int q=int(std::nearbyint(row[c]/scale));
            dst[r*head_cols+c]=uint8_t(std::clamp(q,-127,127));
        }
    }
}
#ifdef __HIPCC__
__device__ void lm_int8(const uint8_t* __restrict__ packed,const float* __restrict__ x,float* logits) {
    int r=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    auto weights=reinterpret_cast<const int8_t*>(packed+r*head_cols);
    float sum=0;
    #pragma unroll 8
    for(int tile=0;tile<24;++tile) {
        int j=tile*32+lane;
        char4 w=reinterpret_cast<const char4*>(weights)[j];
        float4 v=reinterpret_cast<const float4*>(x)[j];
        sum+=int8_t(w.x)*v.x+int8_t(w.y)*v.y+int8_t(w.z)*v.z+int8_t(w.w)*v.w;
    }
    for(int s=16;s;s/=2) sum+=__shfl_xor(sum,s,32);
    if(!lane) logits[r]=sum*reinterpret_cast<const float*>(packed+head_bytes)[r];
}
#endif
}
