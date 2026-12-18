#pragma once
// Included after the scalar reference primitives in decode.hip.
namespace nemo::gpu {
// Preserve the original four-element FMA grouping and wave reduction tree.
template<int K, int Unroll=4>
__device__ float fixed_dot(const U* __restrict__ a,const float* __restrict__ x,int r) {
    static_assert(K%128==0);
    int lane=threadIdx.x%32;
    float sum=0;
    #pragma unroll Unroll
    for(int tile=0;tile<K/128;++tile) {
        int j=tile*32+lane;
#ifdef NEMO_STREAM_WEIGHTS
        auto raw=__builtin_nontemporal_load(reinterpret_cast<const unsigned long long*>(a+r*K)+j);
        ushort4 w=__builtin_bit_cast(ushort4,raw);
#else
        ushort4 w=reinterpret_cast<const ushort4*>(a+r*K)[j];
#endif
        float4 v=reinterpret_cast<const float4*>(x)[j];
        sum+=bf(w.x)*v.x+bf(w.y)*v.y+bf(w.z)*v.z+bf(w.w)*v.w;
    }
    return wave_sum32(sum);
}
#ifndef NEMO_DOT_ONLY
template<int K, bool Activate=false, int Unroll=4>
__device__ void fixed_mv(const U* a,const float* x,float* y) {
    int r=blockIdx.x*(blockDim.x/32)+threadIdx.x/32;
    float sum=fixed_dot<K,Unroll>(a,x,r);
    if(threadIdx.x%32==0) {
        if constexpr(Activate) {
            float v=16.f*tanhf(fmaxf(sum,0.f)/16.f);
            sum=v*v;
        }
        y[r]=sum;
    }
}
// Tune the four high-traffic K=3072 projections without repacking weights.
// A new capture is needed when changing the shape; never mutate it on replay.
struct GemvShape {
    int unroll, waves;
    static GemvShape parse(const char* config) {
        if(!config) return {24,8};
        int u=0,w=0;
        char extra;
        if(std::sscanf(config,"%dx%d%c",&u,&w,&extra)!=2 ||
           !(u==4 || u==8 || u==12 || u==24) || !(w==2 || w==4 || w==8))
            throw std::invalid_argument("NEMO_GEMV expects {4,8,12,24}x{2,4,8}");
        return {u,w};
    }
    template<bool Activate=false>
    void launch(const U* a,const float* x,float* y,int rows) const {
        if(rows%waves) throw std::invalid_argument("incomplete GEMV grid");
        const int grid=rows/waves,block=waves*32;
        switch(unroll) {
        case 8: NEMO_LAUNCH((fixed_mv<D,Activate,8>),grid,block,a,x,y); break;
        case 12: NEMO_LAUNCH((fixed_mv<D,Activate,12>),grid,block,a,x,y); break;
        case 24: NEMO_LAUNCH((fixed_mv<D,Activate,24>),grid,block,a,x,y); break;
        default: NEMO_LAUNCH((fixed_mv<D,Activate,4>),grid,block,a,x,y); break;
        }
    }
};
// Per-role override. Unspecified roles inherit the global GEMV shape. Each
// configuration is immutable for the lifetime of a captured tape.
struct ProjectionPlan {
    GemvShape gdp,head,shared,dense,misc;
    bool bundle;
    static ProjectionPlan parse(const char* config) {
        std::string text=config?config:"24x8";
        auto first=text.find(':');
        GemvShape base=GemvShape::parse(text.substr(0,first).c_str());
        ProjectionPlan p{base,base,base,base,base,true};
        while(first!=std::string::npos) {
            size_t end=text.find(':',first+1);
            auto part=text.substr(first+1,end-first-1);
            first=end;
            if(part=="ref") { p.bundle=false; continue; }
            auto sep=part.find('=');
            if(sep==std::string::npos) throw std::invalid_argument("expected role=shape");
            auto role=part.substr(0,sep);
            auto shape=GemvShape::parse(part.substr(sep+1).c_str());
            if(role=="gdp") p.gdp=shape;
            else if(role=="head") p.head=shape;
            else if(role=="shared") p.shared=shape;
            else if(role=="dense") p.dense=shape;
            else throw std::invalid_argument("unknown GEMV role: "+role);
        }
        return p;
    }
};
// Shared down-projection and the two independent shortcut projections. Blocks
// own disjoint rows. Compute the latent input before routing, not after it.
__device__ void shared_gate_latent(const U* shared_w,const float* hidden,float* shared,
                                   const U* gate,const U* down,const float* x,float* scores,float* latent) {
    int r=blockIdx.x*8+threadIdx.x/32;
    if(r<D) {
        float sum=fixed_dot<2048,16>(shared_w,hidden,r);
        if(threadIdx.x%32==0) shared[r]=sum;
    } else {
        r-=D;
        float sum=fixed_dot<D,24>(r<512?gate:down,x,r<512?r:r-512);
        if(threadIdx.x%32==0) {
            if(r<512) scores[r]=sum;
            else latent[r-512]=sum;
        }
    }
}
// Independent row ranges, identical wave reductions, no inter-block dependencies.
__device__ void dsa_projections(const float* x,const U* q,const U* k,const U* v,const U* ik,
                                float* qo,float* ko,float* vo,float* iko) {
    int r=blockIdx.x*8+threadIdx.x/32;
    auto w=r<2048?q:r<2304?k:r<2560?v:ik;
    auto y=r<2048?qo:r<2304?ko:r<2560?vo:iko;
    r-=r<2048?0:r<2304?2048:r<2560?2304:2560;
    float sum=fixed_dot<3072,24>(w,x,r);
    if(threadIdx.x%32==0) y[r]=sum;
}
__device__ void shared_and_gate(const U* down,const float* hidden,float* shared,
                                const U* gate,const float* routed,float* scores) {
    int r=blockIdx.x*8+threadIdx.x/32;
    bool first=r<D;
    float sum=first?fixed_dot<2048>(down,hidden,r):fixed_dot<D>(gate,routed,r-D);
    if(threadIdx.x%32==0) {
        if(first) shared[r]=sum;
        else scores[r-D]=sum;
    }
}
__device__ void latent_write(const U* w,const float* latent,const float* shared,float* streams,
                             const U* ret,const U* gain) {
    int r=blockIdx.x*8+threadIdx.x/32;
    float update=fixed_dot<768,6>(w,latent,r)+shared[r];
    if(threadIdx.x%32==0) for(int j=0;j<3;++j) {
        float keep=1.f-.1f*logistic(-bf(ret[j]));
        streams[r+j*D]=keep*streams[r+j*D]+2.f*logistic(bf(gain[j]))*update;
    }
}
// Block 0 and block 1 read the same pre-attention streams. Each block keeps
// its original 256-thread RMS tree. Coefficients are invariant across rows.
__device__ void dual_reader(const float* streams,const U* r0,const U* g0,float* x0,
                            const U* r1,const U* g1,float* x1) {
    const U* r=blockIdx.x?r1:r0;
    const U* gain=blockIdx.x?g1:g0;
    float* out=blockIdx.x?x1:x0;
    const float a=logistic(bf(r[0])), b=logistic(bf(r[1])), c=logistic(bf(r[2]));
    float ss=0;
    float row[D/256];
    #pragma unroll
    for(int j=0;j<D/256;++j) {
        int i=j*256+threadIdx.x;
        // Explicit FMA order matches the original normalize() HIP instruction tree.
        float x=fmaf(streams[i+2*D],c,fmaf(streams[i],a,streams[i+D]*b));
        ss=fmaf(x,x,ss);
        row[j]=x;
    }
    float inv=rsqrtf(fmaxf(0.f,blocksum(ss)/D)+1e-5f);
    #pragma unroll
    for(int j=0;j<D/256;++j) {
        int i=j*256+threadIdx.x;
        out[i]=row[j]*inv*bf(gain[i]);
    }
}
// Grid 1, 2 or 3: scalar writes consume only the stripe reduced by this CTA.
// Latent normalization and greedy selection still require grid 1.
__device__ void exchange_write(float* y,Inbox* local,Inbox* remote,float* streams,
                               const U* ret,const U* gain) {
    static_assert(D % (4 * Inbox::capacity) == 0);
    // A mixed grid always uses all three peer lanes. Only the first three
    // CTAs enter exchange, so there are no unused slot counters to advance.
    const int count = gridDim.x == 1 ? D : gridDim.x == 2 ? D/2 : D / Inbox::capacity;
    const int start = blockIdx.x * count;
    exchange(y,count,local,remote);
    __syncthreads();
    for(int j=0;j<3;++j) {
        float keep=1.f-.1f*logistic(-bf(ret[j]));
        float scale=2.f*logistic(bf(gain[j]));
        for(int i=start+threadIdx.x;i<start+count;i+=256)
            streams[i+j*D]=keep*streams[i+j*D]+scale*(y[i]+0.f);
    }
}
// The shortcut activation predates the attention update. This lets independent
// blocks compute routing inputs while the first three wait for their peers.
__device__ void exchange_overlap(float* y,Inbox* local,Inbox* remote,float* streams,
                                  const U* ret,const U* gain,const float* routed,
                                  const U* gate,const U* down,float* scores,float* latent) {
    if(blockIdx.x<Inbox::capacity) {
        exchange_write(y,local,remote,streams,ret,gain);
    } else {
        int row=(blockIdx.x-Inbox::capacity)*8+threadIdx.x/32;
        bool router=row<512;
        int r=router?row:row-512;
        float dot=fixed_dot<D,24>(router?gate:down,routed,r);
        if(threadIdx.x%32==0) (router?scores:latent)[r]=dot;
    }
}
__device__ void exchange_latent(float* arms,Inbox* local,Inbox* remote,const U* gain,float* out) {
    exchange(arms,D+768,local,remote);
    __syncthreads();
    normalize(arms+D,nullptr,gain,nullptr,out,768);
}
#endif // NEMO_DOT_ONLY
} // namespace nemo::gpu
