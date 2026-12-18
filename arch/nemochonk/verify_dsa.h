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
// Two query heads share each K/V load. Keep the same per-head dot, softmax
// and eight-wave accumulation order as logits/softmax_mix. Read the actual
// causal length on device: an AQL tape can replay anywhere in its bucket.
__device__ void verify_scores_pair(Scratch* rows,const float* keys) {
    using namespace dsa_detail;
    auto& r=rows[blockIdx.z];
    int n=min(r.input[1]+1,top), h=2*blockIdx.y;
    int i=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(i>=n) return;
    float a=0, b=0;
    for(int j=lane;j<dim;j+=32) {
        float k=keys[i*dim+j];
        a+=k*r.q[h*dim+j];
        b+=k*r.q[(h+1)*dim+j];
    }
    a=sum32(a);
    b=sum32(b);
    if(!lane) {
        r.hidden[h*n+i]=a/16.f;
        r.hidden[(h+1)*n+i]=b/16.f;
    }
}
__device__ void verify_mix_pair(Scratch* rows,const float* vals) {
    using namespace dsa_detail;
    auto& r=rows[blockIdx.z];
    int n=min(r.input[1]+1,top), h=2*blockIdx.y;
    int j=threadIdx.x, d=blockIdx.x*32+j%32;
    __shared__ float partial[512], p[top], q[top];
    normalize_tile(n,r.hidden+h*n,p,partial);
    normalize_tile(n,r.hidden+(h+1)*n,q,partial);
    float a=0, b=0;
    #pragma unroll 4
    for(int i=j/32;i<n;i+=8) {
        float v=vals[i*dim+d];
        a+=p[i]*v;
        b+=q[i]*v;
    }
    partial[j]=a;
    partial[256+j]=b;
    __syncthreads();
    if(j<32) {
        for(int i=1;i<8;++i) {
            a+=partial[i*32+j];
            b+=partial[256+i*32+j];
        }
        r.mix[h*dim+d]=a;
        r.mix[(h+1)*dim+d]=b;
    }
}
// Normalize once per head instead of once per 32-column output tile.
__device__ void verify_probability(Scratch* rows) {
    using namespace dsa_detail;
    auto& r=rows[blockIdx.y];
    int n=min(r.input[1]+1,top);
    float* p=r.hidden+blockIdx.x*n;
    __shared__ float partial[256];
    normalize_tile(n,p,p,partial);
}
__device__ void verify_weighted(Scratch* rows,const float* vals) {
    using namespace dsa_detail;
    auto& r=rows[blockIdx.z];
    int n=min(r.input[1]+1,top);
    __shared__ float partial[256];
    mix_tile(n,nullptr,vals,r.hidden+blockIdx.y*n,r.mix,partial);
}
inline void verify_dense_dsa(Scratch* rows,int m,void* state,int capacity,int pos,const U* gain,const U* bias) {
    using namespace dsa_detail;
    static_assert(sizeof(Scratch::hidden)>=heads*top*sizeof(float));
    auto* keys=static_cast<float*>(state);
    auto* vals=keys+capacity*dim;
    auto* index=vals+capacity*dim;
    int n=(pos/256+1)*256;
    NEMO_LAUNCH(verify_append,m,256,rows,keys,vals,index,gain,bias);
    static_assert(heads%2==0);
    const char* tile=std::getenv("NEMO_DSA_TILE");
    if(tile && tile[0]=='1' && !tile[1]) {
        NEMO_LAUNCH(verify_scores_pair,dim3(n/8,heads/2,m),256,rows,keys);
        NEMO_LAUNCH(verify_mix_pair,dim3(dim/32,heads/2,m),256,rows,vals);
        return;
    }
    NEMO_LAUNCH(verify_scores,dim3(n/8,heads,m),256,rows,keys,n);
    if(tile && tile[0]=='2' && !tile[1]) {
        NEMO_LAUNCH(verify_probability,dim3(heads,m),256,rows);
        NEMO_LAUNCH(verify_weighted,dim3(dim/32,heads,m),256,rows,vals);
    } else NEMO_LAUNCH(verify_mix,dim3(dim/32,heads,m),256,rows,vals,n);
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
template<int M>
__device__ void verify_dsa_kernel(Scratch* rows,int m,const U* q,const U* k,const U* v,const U* ik) {
    // Eight output channels per block, partitioned as Q 2048, K 256, V 256, index K 128.
    int b=blockIdx.x;
    const U* w=b<256?q:b<288?k:b<320?v:ik;
    float* y=b<256?rows->q:b<288?rows->k:b<320?rows->v:rows->ik;
    int block=b-(b<256?0:b<288?256:b<320?288:320);
    shared_tile<3072,M>(w,rows->x,y,m,block);
}
inline void verify_dsa_projections(Scratch* rows,int m,const U* q,const U* k,const U* v,const U* ik) {
    if(m==2) NEMO_LAUNCH(verify_dsa_kernel<2>,2688/8,256,rows,m,q,k,v,ik);
    else if(m==3) NEMO_LAUNCH(verify_dsa_kernel<3>,2688/8,256,rows,m,q,k,v,ik);
    else if(m==4) NEMO_LAUNCH(verify_dsa_kernel<4>,2688/8,256,rows,m,q,k,v,ik);
    else if(m==16 && std::getenv("NEMO_DSA8")) NEMO_LAUNCH(verify_dsa_kernel<16>,2688/8,256,rows,m,q,k,v,ik);
    else NEMO_LAUNCH(verify_dsa_kernel<0>,2688/8,256,rows,m,q,k,v,ik);
}
}
