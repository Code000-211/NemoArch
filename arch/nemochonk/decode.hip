// Batch-one decode: four layer shards or two tensor-parallel ranks.
#include <hip/hip_runtime.h>
#include "gpu.h"
#include "model.h"
#include <cstdio>
#include <array>
#include <memory>
namespace nemo::gpu {
void check(hipError_t e) {
    if (e != hipSuccess) throw std::runtime_error(std::string("HIP: ")+hipGetErrorString(e));
}
__device__ float bf(uint16_t x) { return __uint_as_float(unsigned(x)<<16); }
}
#include "gpu_moe.h"
#include "gpu_gdp.h"
#include "gpu_dsa.h"
#ifdef NEMO_AQL
#include "aql_decode.h"
#include "int8_head.h"
#endif

namespace nemo::gpu {
using U = uint16_t;
constexpr int D=3072;
__device__ float logistic(float x) {return 1.f/(1.f+expf(-x));}
__device__ float wave_sum32(float x) {
    for(int i=16;i;i/=2) x+=__shfl_xor(x,i,32);
    return x;
}
__device__ void matvec(const U* __restrict__ a,const float* __restrict__ x,float* y,int n,int rows) {
    int r=blockIdx.x*8+threadIdx.x/32, lane=threadIdx.x%32;
    if(r>=rows) return;
    float sum=0;
    for(int j=4*lane;j<n;j+=128) {
        ushort4 w=reinterpret_cast<const ushort4*>(a+r*n)[j/4];
        float4 v=reinterpret_cast<const float4*>(x)[j/4];
        sum+=bf(w.x)*v.x+bf(w.y)*v.y+bf(w.z)*v.z+bf(w.w)*v.w;
    }
    sum=wave_sum32(sum);
    if(!lane) y[r]=sum;
}
__device__ void embed(const U* e,float* streams,const int* input) {
    if(input) e+=input[0]*D;
    int i=blockIdx.x*256+threadIdx.x;
    streams[i]=streams[i+D]=streams[i+2*D]=bf(e[i]);
}
__device__ float blocksum(float x) {
    __shared__ float sums[8];
    int t=threadIdx.x;
    x=wave_sum32(x);
    if(t%32==0) sums[t/32]=x;
    __syncthreads();
    float v=t%32<8?sums[t%32]:0;
    __syncthreads();
    return wave_sum32(v);
}
// Either a three-stream read + RMS, a latent RMS or the indexer's LayerNorm.
__device__ void normalize(const float* in,const U* read,const U* gain,const U* bias,float* out,int n) {
    float ss=0, sum=0;
    for(int i=threadIdx.x;i<n;i+=256) {
        float x=in[i];
        if(read) x=x*logistic(bf(read[0]))+in[i+D]*logistic(bf(read[1]))+in[i+2*D]*logistic(bf(read[2]));
        out[i]=x; ss+=x*x; sum+=x;
    }
    float mean=bias?blocksum(sum)/n:0;
    float inv=rsqrtf(fmaxf(0.f,blocksum(ss)/n-mean*mean)+(bias?1e-6f:1e-5f));
    for(int i=threadIdx.x;i<n;i+=256) out[i]=(out[i]-mean)*inv*bf(gain[i])+(bias?bf(bias[i]):0.f);
}
__device__ void write_streams(float* s,const float* y,const float* shared,const U* ret,const U* gain) {
    int i=blockIdx.x*256+threadIdx.x;
    float update=y[i]+(shared?shared[i]:0.f);
    for(int j=0;j<3;++j) s[i+j*D]=(1.f-.1f*logistic(-bf(ret[j])))*s[i+j*D]+2.f*logistic(bf(gain[j]))*update;
}
__device__ void relu_sq(float* x) {
    int i=blockIdx.x*256+threadIdx.x;
    float v=16.f*tanhf(fmaxf(x[i],0.f)/16.f); x[i]=v*v;
}
__device__ void route(const float* logits,const float* bias,const Expert* table,Expert* selected) {
    __shared__ float scores[512], adjusted[512];
    __shared__ int winner[512];
    int t=threadIdx.x;
    scores[t]=logistic(logits[t]); adjusted[t]=scores[t]+bias[t];
    float total=0;
    for(int k=0;k<10;++k) {
        winner[t]=t; __syncthreads();
        for(int stride=256;stride;stride/=2) {
            if(t<stride) {
                int a=winner[t],b=winner[t+stride];
                if(adjusted[b]>adjusted[a] || (adjusted[a]==adjusted[b] && b<a)) winner[t]=b;
            }
            __syncthreads();
        }
        if(!t) {
            int id=winner[0]; selected[k]=table[id]; selected[k].weight=scores[id];
            total+=scores[id]; adjusted[id]=-INFINITY;
        }
        __syncthreads();
    }
    if(!t) for(int k=0;k<10;++k) selected[k].weight*=3.16f/total;
}
struct Scratch {
    float streams[3*D],x[D],routed[D],y[D],hidden[40960],logits[262144];
    // Shared FFN output followed by the latent MoE sum: one TP collective.
    float arms[D+768];
    float q[4096],k[9216],v[4608],beta[72],decay[24],gate[1536],mix[4096];
    float iq[512],ik[128],iw[4],scores[512],latent[768];
    Expert selected[10];
#ifdef NEMO_TP2
    alignas(16) float peer[2*(D+768)];
    int input[2];
    float history[2*8192];
    float packed_gdp[9264];
#ifdef NEMO_AQL
    alignas(16) float draft[2*D],residual[D],target[D];
    int verify_input[32];
#endif
#endif
};
#ifdef NEMO_TP2
enum class Split { replicated, rows, columns };
static Split rank_split(std::string_view key,int layer) {
    if(key=="output.weight" || key.ends_with(".attention.wq.weight") ||
       key.ends_with(".w1.weight") || key.ends_with(".w1.weight_scale")) return Split::rows;
    if(key.ends_with(".attention.wo.weight") || key.ends_with(".w2.weight") ||
       key.ends_with(".w2.weight_scale")) return Split::columns;
    if(layer>=0 && hybrid_pattern[layer]=='M') {
        auto field=key.substr(key.find('.',7)+1);
        if(field=="attention.wk.weight" || field=="attention.wv.weight" ||
           field=="attention.w_beta.weight" || field=="attention.w_decay.weight" ||
           field=="attention.wo_gate.weight" || field=="attention.o_norm.weight" ||
           field=="attention.q_conv1d.weight" || field=="attention.k_conv1d.weight" ||
           field=="attention.v_conv1d.weight" || field=="attention.decay.A_log" ||
           field=="attention.decay.dt_bias") return Split::rows;
    }
    return Split::replicated;
}
#endif
struct Rank {
    int id=-1;
    uint8_t* mem=nullptr;
    Scratch* b=nullptr;
    std::unordered_map<std::string,const uint8_t*> tensors;
    std::array<void*,73> states{};
#ifdef NEMO_AQL
    AqlRank aql;
    bool int8_head=false;
    bool mtp=false;
    int draft_rows=131072;
    U* draft_matrix=nullptr;
    int* draft_map=nullptr;
    Scratch* verify_rows=nullptr;
    std::array<std::array<void*,72>,16> snap{};
    gdp_detail::State* anchors[17]{};
    int max_rows=4;
    void prepare(int capacity) {
        aql.open(id);
        int index=0;
        if(mtp) {
            if(const char* span=std::getenv("NEMO_PREFILL_ROWS")) max_rows=std::clamp(std::atoi(span),max_rows,16);
            if(const char* span=std::getenv("NEMO_LOOKAHEAD")) max_rows=std::clamp(std::atoi(span),max_rows,16);
            if(const char* span=std::getenv("NEMO_COPY_DEPTH")) max_rows=std::max(max_rows,1+std::clamp(std::atoi(span),0,5));
            check(hipMalloc(&verify_rows,sizeof(Scratch)*max_rows));
            for(int t=0;t<=max_rows;t++) check(hipMalloc(&anchors[t],32*sizeof(gdp_detail::State)));
        }
        for(int l=0;l<72+mtp;l++) {
            const char kind=l==72?'*':hybrid_pattern[l];
            size_t bytes=0;
            if(kind=='M') bytes=sizeof(gdp_detail::State);
            if(kind=='*') {
                using namespace dsa_detail;
                bytes=sizeof(float)*(capacity*(2*dim+idim+1)+heads*top)+sizeof(int)*top;
            }
            if(bytes) {
                if(mtp && kind=='M') {
                    states[l]=anchors[0]+index;
                    for(int t=0;t<max_rows;t++) snap[t][l]=anchors[t+1]+index;
                    ++index;
                } else check(hipMalloc(&states[l],bytes));
                check(hipMemset(states[l],0,bytes));
            }
        }
        check(hipDeviceSynchronize());
    }
#endif
    std::array<Expert*,73> tables{};
    ~Rank() {
        if(id<0) return;
        if(hipSetDevice(id)!=hipSuccess) return;
        auto release=[](void* ptr){
            if(ptr && hipFree(ptr)!=hipSuccess) std::fprintf(stderr,"HIP release failed\n");
        };
#ifdef NEMO_AQL
        if(mtp) {
            for(int l=0;l<72;l++) if(hybrid_pattern[l]=='M') states[l]=nullptr;
            for(auto ptr:anchors) release(ptr);
            release(verify_rows);
            release(draft_matrix);
            release(draft_map);
        }
#endif
        for(auto ptr:states) release(ptr);
        for(auto ptr:tables) release(ptr);
        release(b); release(mem);
    }
    void load(int device,const Weights& w,int begin,int end) {
#ifdef NEMO_TP2
        if(device!=0 && device!=1) throw std::runtime_error("expected TP2 rank 0 or 1");
#endif
        id=device; check(hipSetDevice(id));
        hipDeviceProp_t prop{}; check(hipGetDeviceProperties(&prop,id));
        if(std::string(prop.gcnArchName).find("gfx1201")!=0 || prop.warpSize!=32) throw std::runtime_error("expected gfx1201 wave32");
        struct Upload {
            std::string key;
            const uint8_t* src;
            size_t bytes;
#ifdef NEMO_TP2
            size_t half_row=0;
#endif
        };
        std::vector<Upload> list;
#ifdef NEMO_AQL
        std::vector<uint8_t> head;
        if(const char* mode=std::getenv("NEMO_MTP"))
            mtp=mode[0]>='1' && mode[0]<='5' && !mode[1];
        if(mtp) max_rows=std::max(max_rows,1+std::atoi(std::getenv("NEMO_MTP")));
        if(mtp) {
            const auto& linear=w.at("mtp_linear.weight");
            if(linear.dtype!="BF16" || linear.shape!=std::vector<size_t>{D,2*D})
                throw std::runtime_error("invalid MTP linear tensor");
        }
        if(const char* type=std::getenv("NEMO_LM_HEAD")) {
            int8_head=std::string(type)=="int8";
            if(!int8_head && std::string(type)!="bf16") throw std::invalid_argument("NEMO_LM_HEAD: int8 or bf16");
        }
#endif
        for(const auto& [key,t]:w.tensors) {
            int layer=-1;
            if(key.starts_with("layers.")) {
                layer=std::stoi(key.substr(7));
                if(layer<begin || layer>=end || key.ends_with("qscale_weight")) continue;
#ifdef NEMO_AQL
            } else if(mtp && (key.starts_with("mtp_layers.0.") || key=="mtp_linear.weight" || key.starts_with("mtp_norm"))) {
                // Leave layer=-1: DSA and MoE use suffix-based splits, not GDP rules.
                if(key.ends_with("qscale_weight")) continue;
#endif
            } else if(!((begin==0 && key=="tok_embeddings.weight") || (end==72 && (key=="output.weight" || key=="norm.weight" || key=="wide_residual_readout.read_logit")))) continue;
#ifdef NEMO_NORMAL_SCALES
            if(key.ends_with(".weight_scale") && key.find(".experts.")!=std::string::npos &&
               (t.dtype!="U8" || std::memchr(t.data,0,t.size()) || std::memchr(t.data,255,t.size())))
                throw std::runtime_error("special E8M0 scale; use general decoder: "+key);
#endif
            Upload u{key,t.data,t.size()*(t.dtype=="U8"?1:t.dtype=="BF16"?2:4)};
#ifdef NEMO_TP2
            auto split=rank_split(key,layer);
            if(split!=Split::replicated) {
                if(!u.bytes || t.size()%2) throw std::runtime_error("invalid TP2 split: "+key);
                u.bytes/=2;
                if(split==Split::columns) {
                    if(t.shape.size()!=2 || t.shape[1]%2) throw std::runtime_error("invalid TP2 columns: "+key);
                    u.half_row=u.bytes/t.shape[0];
                }
                u.src+=id*(u.half_row?u.half_row:u.bytes);
            }
#endif
#ifdef NEMO_AQL
            if(int8_head && key=="output.weight") {
                if(t.dtype!="BF16" || t.shape!=std::vector<size_t>{262144,D} || u.bytes!=2*head_bytes)
                    throw std::runtime_error("invalid LM head tensor");
                head.resize(head_bytes+sizeof(float)*vocab_shard);
                pack_head(u.src,head.data(),vocab_shard);
                u.src=head.data(); u.bytes=head.size();
            }
#endif
            list.push_back(std::move(u));
        }
        std::sort(list.begin(),list.end(),[](auto& a,auto& b){return std::less<const uint8_t*>{}(a.src,b.src);});
#ifdef NEMO_AQL
        std::unordered_map<std::string,int> order;
        int seq=1;
        for(int l=begin;l<end;++l) if(hybrid_pattern[l]=='M')
            for(const char* name:{"wq","wk","wv","w_beta","w_decay","wo_gate"})
                order["layers."+std::to_string(l)+".attention."+name+".weight"]=seq++;
        auto priority=[&](const Upload& item){auto it=order.find(item.key);return it==order.end()?0:it->second;};
        std::stable_sort(list.begin(),list.end(),[&](const auto& a,const auto& b){return priority(a)<priority(b);});
#endif
        size_t size=0;
        for(const auto& u:list) size+=(u.bytes+255)&~size_t(255);
        size_t free,total; check(hipMemGetInfo(&free,&total));
        if(free<size+(1ull<<30)) throw std::runtime_error("insufficient free VRAM");
        char pci[32]; check(hipDeviceGetPCIBusId(pci,sizeof pci,id));
        std::fprintf(stderr,"GPU %d %s layers [%d,%d) %.2f GiB\n",id,pci,begin,end,size/1073741824.);
#ifdef NEMO_AQL
        if(mtp && !int8_head && std::getenv("NEMO_DRAFT_VOCAB")) {
            int vocab=std::stoi(std::getenv("NEMO_DRAFT_VOCAB"));
            if(vocab<2048 || vocab>262144 || vocab%2048) throw std::invalid_argument("draft vocab must be a multiple of 2048");
            draft_rows=vocab/2;
            if(vocab!=262144) {
                size_t bytes=size_t(draft_rows)*D*sizeof(U);
                if(std::getenv("NEMO_PROMPT_VOCAB")) {
                    check(hipMalloc(&draft_map,sizeof(int)*draft_rows));
                    std::vector<int> ids(draft_rows);
                    for(int j=0;j<draft_rows;j++) ids[j]=id*draft_rows+j;
                    check(hipMemcpy(draft_map,ids.data(),ids.size()*sizeof(int),hipMemcpyHostToDevice));
                }
                check(hipMalloc(&draft_matrix,bytes));
                check(hipMemcpy(draft_matrix,reinterpret_cast<const char*>(w.at("output.weight").data)+id*bytes,bytes,hipMemcpyHostToDevice));
            }
        }
#endif
        check(hipMalloc(&mem,size)); check(hipMalloc(&b,sizeof(Scratch)));
        size_t offset=0;
#ifdef NEMO_TP2
        // Reuse one uninitialized staging buffer across all strided weights and scales.
        std::unique_ptr<uint8_t[]> packed;
        size_t capacity=0;
#endif
        for(const auto& u:list) {
            tensors.emplace(u.key,mem+offset);
            auto src=u.src;
#ifdef NEMO_TP2
            if(u.half_row) {
                if(capacity<u.bytes) {
                    packed.reset(new uint8_t[u.bytes]);
                    capacity=u.bytes;
                }
                for(size_t i=0;i<u.bytes;i+=u.half_row)
                    std::memcpy(packed.get()+i,src+2*i,u.half_row);
                src=packed.get();
            }
#endif
            check(hipMemcpy(mem+offset,src,u.bytes,hipMemcpyHostToDevice));
            offset+=(u.bytes+255)&~size_t(255);
        }
#ifdef NEMO_AQL
        // The six projections share the same 3072-element input. Pack directly
        // into one device matrix per layer without a second persistent copy.
        for(int l=begin;l<end;++l) if(hybrid_pattern[l]=='M') {
            auto p="layers."+std::to_string(l)+".attention.";
            const char* names[]={"wq","wk","wv","w_beta","w_decay","wo_gate"};
            size_t rows[]={1536,4608,2304,36,12,768};
            size_t offset=0;
            for(int j=0;j<6;++j) {
                auto name=p+names[j]+".weight";
                if(w.at(name).dtype!="BF16" || w.at(name).size()!=2*rows[j]*D)
                    throw std::runtime_error("invalid GDP projection: "+name);
                if(!j) tensors.emplace(p+"fused",tensors.at(name));
                // List ordering at upload guarantees contiguous placement.
                if(tensors.at(name)!=tensors.at(p+"fused")+offset) throw std::runtime_error("non-contiguous GDP packing");
                offset+=2*rows[j]*D;
            }
        }
#endif
        auto load_table=[&](int slot,const std::string& prefix) {
            std::vector<Expert> host;
            for(int j=0;j<512;++j) {
                auto p=prefix+".experts."+std::to_string(j)+".";
                auto field=[&](std::string name,size_t rows,size_t cols){
                    const auto& t=w.at(p+name);
                    if(t.dtype!="U8" || t.shape!=std::vector<size_t>{rows,cols}) throw std::runtime_error(p+name);
                    return tensors.at(p+name);
                };
                host.push_back({field("w1.weight",4096,384),field("w1.weight_scale",4096,24),field("w2.weight",768,2048),field("w2.weight_scale",768,128),0});
            }
            check(hipMalloc(&tables[slot],512*sizeof(Expert)));
            check(hipMemcpy(tables[slot],host.data(),512*sizeof(Expert),hipMemcpyHostToDevice));
        };
        for(int l=begin;l<end;++l) if(hybrid_pattern[l]=='E')
            load_table(l-1,"layers."+std::to_string(l-1));
#ifdef NEMO_AQL
        if(mtp) load_table(72,"mtp_layers.0");
#endif
    }
};
}
#ifdef NEMO_AQL
#include "fused.h"
#include "wave_router.h"
#endif
#include "graph.h"
