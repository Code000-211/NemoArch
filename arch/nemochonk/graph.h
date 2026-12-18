// Included by decode.hip after device definitions.
#ifdef NEMO_TP2
#include <coroutine>
#ifdef NEMO_AQL
#include "draft.h"
#include "prompt_mv.h"
#include "verify.h"
#include "prompt_gdp.h"
#include "verify_dsa.h"
#include "confidence.h"
#endif
#endif
namespace nemo {
using namespace gpu;
#ifdef NEMO_TP2
constexpr int tp=2;
// The host advances both GPU queues to the next collective before waiting.
// A single submission thread avoids OS scheduling skew between ranks.
struct RankTask {
    struct promise_type {
        std::exception_ptr error;
        RankTask get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { error=std::current_exception(); }
    };
    std::coroutine_handle<promise_type> handle;
    ~RankTask(){ handle.destroy(); }
    void advance() {
        handle.resume();
        if(handle.promise().error) std::rethrow_exception(handle.promise().error);
    }
};
__global__ void sum_peer(float* local,const float* remote) {
    int j=blockIdx.x*256+threadIdx.x;
    local[j]+=remote[j];
}
#else
constexpr int tp=1;
#endif
struct GpuModel::Impl {
    const Weights& w;
    int capacity,pos=0;
    bool device_commit=false;
#ifdef NEMO_AQL
    int next_token=-1;
    int peer_blocks=1;
    bool overlap=false;
    ProjectionPlan gemv=ProjectionPlan::parse(std::getenv("NEMO_GEMV"));
#endif
    Rank ranks[4/tp];
    static constexpr int cuts[]={0,21,39,57,72};
    Impl(const Weights& weights,int cap):w(weights),capacity(cap) {
        if(cap<1 || cap>8192) throw std::runtime_error("GPU context must be 1..8192");
#ifdef NEMO_AQL
        if(const char* blocks=std::getenv("NEMO_PEER_BLOCKS")) {
            if(std::string(blocks)=="3") peer_blocks=3;
            else if(std::string(blocks)=="2") peer_blocks=2;
            else if(std::string(blocks)!="1") throw std::invalid_argument("NEMO_PEER_BLOCKS: 1, 2 or 3");
        }
#endif
#ifdef NEMO_AQL
        overlap=std::getenv("NEMO_OVERLAP") && std::string(std::getenv("NEMO_OVERLAP"))=="1";
        if(overlap && peer_blocks!=3) throw std::invalid_argument("NEMO_OVERLAP requires three peer blocks");
#endif
        int n=0; check(hipGetDeviceCount(&n));
#ifdef NEMO_TP2
        if(n!=2) throw std::runtime_error("TP2 requires exactly two visible gfx1201 devices");
        for(int i=0;i<2;++i) {
            int access=0; check(hipDeviceCanAccessPeer(&access,i,1-i));
            if(!access) throw std::runtime_error("TP2 requires bidirectional peer access");
            check(hipSetDevice(i));
            check(hipDeviceEnablePeerAccess(1-i,0));
            ranks[i].load(i,w,0,72);
#ifdef NEMO_AQL
            ranks[i].prepare(capacity);
#endif
        }
#else
        if(n!=4) throw std::runtime_error("expose exactly four gfx1201 devices");
        for(int i=0;i<4;i++) ranks[i].load(i,w,cuts[i],cuts[i+1]);
#endif
    }
    Vec step(int token,bool logits,bool greedy=false,int steps=1,int draft_pos=-1,const int* candidates=nullptr,int m=1,bool fused=false,bool lookup_cache=false) {
#ifdef NEMO_AQL
        const bool verifying=candidates!=nullptr;
        const bool drafting=draft_pos>=0;
        const int pos=drafting?draft_pos:this->pos;
#endif
        if(pos>=capacity || token<0 || token>=262144) throw std::out_of_range("GPU token or position");
#ifdef NEMO_TP2
        if(steps<1 || steps>4 || (!greedy && steps!=1)) throw std::invalid_argument("invalid replay group");
        steps=std::min({steps,capacity-pos,256-pos%256});
        Vec host(logits?(greedy?2*steps:262144):0);
        auto worker=[&](int i) -> RankTask {
            int phase=0;
            const int begin=0,end=72;
#else
        std::array<float,3*D> transfer;
        for(int i=0;i<4;++i) {
            const int begin=cuts[i],end=cuts[i+1];
#endif
            check(hipSetDevice(i));
            Rank& rank=ranks[i]; Scratch* b=rank.b;
#if defined(NEMO_TP2) && !defined(NEMO_AQL)
            // Alternating mailboxes keep the next send from overwriting an unread partial.
            struct Reduction : std::suspend_always {
                float* local; float* received; int n;
                void await_resume() const { sum_peer<<<n/256,256>>>(local,received); }
            };
            auto reduce=[&](float* x,int n){
                int off=(phase++%2)*(D+768);
                check(hipMemcpyPeerAsync(ranks[1-i].b->peer+off,1-i,x,i,n*sizeof(float),nullptr));
                return Reduction{{},x,b->peer+off,n};
            };
#endif
            auto weight=[&](const std::string& key,size_t count){
                const auto& t=w.at(key);
                if(t.dtype!="BF16" || t.size()!=count) throw std::runtime_error("invalid BF16: "+key);
                return reinterpret_cast<const U*>(rank.tensors.at(key));
            };
            auto mv=[&](const std::string& name,const float* x,float* y,int n,int rows,int split=0){
                auto a=weight(name+".weight",size_t(n)*rows);
                if(split==1) rows/=tp;
                if(split==2) n/=tp;
#ifdef NEMO_AQL
                if(rows%8==0 && n==3072) { (rows==131072?gemv.head:gemv.misc).launch(a,x,y,rows); return; }
                if(rows%8==0 && n==6144) { NEMO_LAUNCH((fixed_mv<6144,false,8>),rows/8,256,a,x,y); return; }
                if(rows%8==0 && n==768) { NEMO_LAUNCH((fixed_mv<768,false,6>),rows/8,256,a,x,y); return; }
                if(rows%8==0 && n==2048) { NEMO_LAUNCH((fixed_mv<2048,false,16>),rows/8,256,a,x,y); return; }
#endif
                NEMO_LAUNCH(matvec,(rows+7)/8,256,a,x,y,n,rows);
            };
            auto read=[&](const std::string& reader,const std::string& norm,float* out){
#ifdef NEMO_AQL
                NEMO_LAUNCH(dual_reader,1,256,b->streams,weight(reader+".read_logit",3),weight(norm+".weight",D),out,
                    static_cast<const U*>(nullptr),static_cast<const U*>(nullptr),static_cast<float*>(nullptr));
#else
                NEMO_LAUNCH(normalize,1,256,b->streams,weight(reader+".read_logit",3),weight(norm+".weight",D),static_cast<const U*>(nullptr),out,D);
#endif
            };
#ifdef NEMO_AQL
            auto reduce_write=[&](const std::string& port){
                NEMO_LAUNCH(exchange_write,peer_blocks,256,b->y,rank.aql.inbox,ranks[1-i].aql.inbox,b->streams,
                    weight(port+".writer.discount.retention_logit",3),weight(port+".writer.write_logit",3));
            };
#endif
            auto write=[&](const std::string& port,const float* add){
                NEMO_LAUNCH(write_streams,12,256,b->streams,b->y,add,weight(port+".writer.discount.retention_logit",3),weight(port+".writer.write_logit",3));
            };
#ifdef NEMO_AQL
            const int* input=b->input;
            if(verifying) {
                if(fused) {
                    for(int t=0;t<m-1;++t) {
#include "draft.inc"
                        if(rank.draft_matrix) gemv.head.launch(rank.draft_matrix,b->target,b->logits,rank.draft_rows);
                        else mv("output",b->target,b->logits,D,262144,1);
                        launch_confidence(b,i,rank.aql.inbox,ranks[1-i].aql.inbox,rank.draft_rows,rank.draft_map);
                        NEMO_LAUNCH(draft_link,1,32,b,t);
                    }
                }
#include "verify.inc"
                co_return;
            }
            if(drafting) {
#include "draft.inc"
            } else {
#else
            const int* input=nullptr;
#endif
            if(tp==2 || !i) NEMO_LAUNCH(embed,12,256,weight("tok_embeddings.weight",262144*D)+(input?0:token*D),b->streams,input);
#ifndef NEMO_TP2
            else check(hipMemcpy(b->streams,transfer.data(),sizeof(transfer),hipMemcpyHostToDevice));
#endif
            for(int l=begin;l<end;++l) {
                char type=hybrid_pattern[l]; if(type=='E') continue;
                const auto p="layers."+std::to_string(l)+".", a=p+"attention.", idx=a+"indexer.";
                bool shortcut=rank.tables[l]!=nullptr;
#ifndef NEMO_AQL
                if(shortcut) read(p+"shortcut_moe_reader",p+"shortcut_moe_pre_norm",b->routed);
#endif
                if(type!='-') {
#ifdef NEMO_AQL
                    if(shortcut) {
                        NEMO_LAUNCH(dual_reader,2,256,b->streams,weight(p+"attention_connection.reader.read_logit",3),
                            weight(p+"attention_norm.weight",D),b->x,weight(p+"shortcut_moe_reader.read_logit",3),
                            weight(p+"shortcut_moe_pre_norm.weight",D),b->routed);
                    } else
#endif
                    read(p+"attention_connection.reader",p+"attention_norm",b->x);
                    if(type=='M') {
#ifdef NEMO_AQL
                        auto z=b->packed_gdp;
                        gemv.gdp.launch(reinterpret_cast<const U*>(rank.tensors.at(a+"fused")),b->x,z,9264);
                        run_gdp(rank.states[l],z,z+1536,z+6144,z+8448,z+8484,z+8496,
#else
                        mv(a+"wq",b->x,b->q,D,3072,1); mv(a+"wk",b->x,b->k,D,9216,1); mv(a+"wv",b->x,b->v,D,4608,1);
                        mv(a+"w_beta",b->x,b->beta,D,72,1); mv(a+"w_decay",b->x,b->decay,D,24,1); mv(a+"wo_gate",b->x,b->gate,D,1536,1);
                        run_gdp(rank.states[l],b->q,b->k,b->v,b->beta,b->decay,b->gate,
#endif
                            weight(a+"q_conv1d.weight",4*3072),weight(a+"k_conv1d.weight",4*9216),weight(a+"v_conv1d.weight",4*4608),
                            weight(a+"decay.A_log",24),weight(a+"decay.dt_bias",24),weight(a+"o_norm.weight",1536),b->mix);
                    } else {
#ifdef NEMO_AQL
                        NEMO_LAUNCH(dsa_projections,2688/8,256,b->x,weight(a+"wq.weight",4096*D),
                            weight(a+"wk.weight",256*D),weight(a+"wv.weight",256*D),weight(idx+"wk.weight",128*D),
                            b->q,b->k,b->v,b->ik);
#else
                        mv(a+"wq",b->x,b->q,D,4096,1); mv(a+"wk",b->x,b->k,D,256); mv(a+"wv",b->x,b->v,D,256);
                        mv(idx+"wk",b->x,b->ik,D,128);
#endif
                        if(pos>=2048) {
                            NEMO_LAUNCH(normalize,1,256,b->x,static_cast<const U*>(nullptr),weight(idx+"q_input_norm.weight",D),weight(idx+"q_input_norm.bias",D),b->y,D);
                            mv(idx+"wq_b",b->y,b->iq,D,512); mv(idx+"weights_proj",b->x,b->iw,D,4);
                        }
                        run_dsa(rank.states[l],pos,capacity,b->q,b->k,b->v,b->iq,b->ik,b->iw,
                                weight(idx+"k_norm.weight",128),weight(idx+"k_norm.bias",128),b->mix,input?input+1:nullptr);
                    }
                    mv(a+"wo",b->mix,b->y,type=='M'?1536:4096,D,2);
#ifdef NEMO_AQL
                    if(shortcut && overlap) {
                        NEMO_LAUNCH(exchange_overlap,3+1280/8,256,b->y,rank.aql.inbox,ranks[1-i].aql.inbox,b->streams,
                            weight(p+"attention_connection.writer.discount.retention_logit",3),
                            weight(p+"attention_connection.writer.write_logit",3),b->routed,
                            weight(p+"gate.weight",512*D),weight(p+"routed_expert_down_proj.weight",768*D),
                            b->scores,b->latent);
                    } else reduce_write(p+"attention_connection");
#else
#ifdef NEMO_TP2
                    co_await reduce(b->y,D);
#endif
                    write(p+"attention_connection",nullptr);
#endif
                }
                if(shortcut || type=='-') {
                    read(p+"ffn_connection.reader",p+"ffn_norm",b->x);
                    int width=shortcut?4096:12288;
                    auto f=p+(shortcut?"shared_experts.":"ffn.ffn.");
#ifdef NEMO_AQL
                    (shortcut?gemv.shared:gemv.dense).launch<true>(weight(f+"w1.weight",D*width),b->x,b->hidden,width/tp);
#else
                    mv(f+"w1",b->x,b->hidden,D,width,1);
                    NEMO_LAUNCH(relu_sq,width/(256*tp),256,b->hidden);
#endif
#ifdef NEMO_AQL
                    if(shortcut && overlap) {
                        mv(f+"w2",b->hidden,b->arms,width,D,2);
                    } else if(shortcut && gemv.bundle) {
                        NEMO_LAUNCH(shared_gate_latent,(D+512+768)/8,256,weight(f+"w2.weight",D*width),b->hidden,b->arms,
                            weight(p+"gate.weight",512*D),weight(p+"routed_expert_down_proj.weight",768*D),
                            b->routed,b->scores,b->latent);
                    } else if(shortcut) {
                        NEMO_LAUNCH(shared_and_gate,(D+512)/8,256,weight(f+"w2.weight",D*width),b->hidden,b->arms,
                            weight(p+"gate.weight",512*D),b->routed,b->scores);
                    } else
#endif
                    mv(f+"w2",b->hidden,shortcut?b->arms:b->y,width,D,2);
#ifdef NEMO_AQL
                    if(!shortcut) reduce_write(p+"ffn_connection");
#elif defined(NEMO_TP2)
                    if(!shortcut) co_await reduce(b->y,D);
#endif
                    if(shortcut) {
#ifndef NEMO_AQL
                        mv(p+"gate",b->routed,b->scores,D,512);
#endif
                        auto& bias=w.at(p+"router_biases");
                        if(bias.dtype!="F32" || bias.size()!=512) throw std::runtime_error("bad routing bias");
#ifdef NEMO_AQL
                        NEMO_LAUNCH(wave_route,1,32,b->scores,reinterpret_cast<const float*>(rank.tensors.at(p+"router_biases")),rank.tables[l],b->selected);
#else
                        NEMO_LAUNCH(route,1,512,b->scores,reinterpret_cast<const float*>(rank.tensors.at(p+"router_biases")),rank.tables[l],b->selected);
#endif
#ifdef NEMO_AQL
                        if(!gemv.bundle && !overlap)
#endif
                        mv(p+"routed_expert_down_proj",b->routed,b->latent,D,768);
                        launch_moe(b->selected,b->latent,b->hidden,b->arms+D);
#ifdef NEMO_AQL
                        NEMO_LAUNCH(exchange_latent,1,256,b->arms,rank.aql.inbox,ranks[1-i].aql.inbox,
                            weight(p+"routed_expert_norm.weight",768),b->latent);
#else
#ifdef NEMO_TP2
                        co_await reduce(b->arms,D+768);
#endif
                        NEMO_LAUNCH(normalize,1,256,b->arms+D,static_cast<const U*>(nullptr),weight(p+"routed_expert_norm.weight",768),static_cast<const U*>(nullptr),b->latent,768);
#endif
#ifdef NEMO_AQL
                        NEMO_LAUNCH(latent_write,D/8,256,weight(p+"routed_expert_up_proj.weight",D*768),
                            b->latent,b->arms,b->streams,weight(p+"ffn_connection.writer.discount.retention_logit",3),
                            weight(p+"ffn_connection.writer.write_logit",3));
#else
                        mv(p+"routed_expert_up_proj",b->latent,b->y,768,D);
#endif
                    }
#ifndef NEMO_AQL
                    write(p+"ffn_connection",shortcut?b->arms:nullptr);
#endif
                }
                check(hipGetLastError());
            }
#ifdef NEMO_AQL
            if(logits || rank.mtp) read("wide_residual_readout","norm",rank.mtp?b->target:b->x);
            }
#endif
#ifndef NEMO_TP2
            if(i<3) check(hipMemcpy(transfer.data(),b->streams,sizeof(transfer),hipMemcpyDeviceToHost));
            else
#endif
            if(logits) {
#ifndef NEMO_AQL
                read("wide_residual_readout","norm",b->x);
#endif
#ifdef NEMO_AQL
                auto* head_input=rank.mtp?b->target:b->x;
                if(rank.int8_head) {
                    NEMO_LAUNCH(lm_int8,131072/8,256,rank.tensors.at("output.weight"),head_input,b->logits);
                } else if(drafting && greedy && rank.draft_matrix) gemv.head.launch(rank.draft_matrix,head_input,b->logits,rank.draft_rows);
                else mv("output",head_input,b->logits,D,262144,1);
#else
                mv("output",b->x,b->logits,D,262144,1);
#endif
                check(hipGetLastError());
#ifdef NEMO_AQL
                if(greedy && drafting) {
                    launch_confidence(b,i,rank.aql.inbox,ranks[1-i].aql.inbox,rank.draft_rows,rank.draft_map);
                } else if(greedy) {
                    NEMO_LAUNCH(greedy_local,128,256,b->logits,b->scores,i);
                    NEMO_LAUNCH(exchange_greedy_global,1,256,b->scores,i,rank.aql.inbox,
                        ranks[1-i].aql.inbox,b->peer,b->input,b->history);
                }
#elif defined(NEMO_TP2)
                co_await std::suspend_always{};
                check(hipMemcpy(host.data()+i*131072,b->logits,131072*sizeof(float),hipMemcpyDeviceToHost));
#else
                Vec host(262144);
                check(hipMemcpy(host.data(),b->logits,host.size()*sizeof(float),hipMemcpyDeviceToHost));
                ++pos; return host;
#endif
            }
#ifdef NEMO_AQL
            co_return;
#else
            else check(hipDeviceSynchronize());
#endif
#ifdef NEMO_TP2
        };
#ifdef NEMO_AQL
        // The tape contains only kernel dispatches. Per-step data is in stable VRAM,
        // never captured by value. Geometry changes on 256-position boundaries.
        int args[]={token,pos};
        int key=16*(pos/256)+8*int(lookup_cache)+int(logits)+2*int(greedy)+4*int(fused);
        if(fused) {
            if(!greedy || !verifying || !pos || !(pos%256) || m<2 || m>ranks[0].max_rows || pos+m>capacity || (pos+m-1)/256!=pos/256 || ranks[0].int8_head)
                throw std::invalid_argument("invalid fused MTP span");
            host.resize(3*m-1);
            args[1]=pos-1;
            for(int i=0;i<2;++i) {
                rad_check(rad_dev_set(i));
                check(hipMemcpy(ranks[i].b->input,args,sizeof args,hipMemcpyHostToDevice));
            }
        } else if(verifying) {
            if(m<2 || m>ranks[0].max_rows || pos+m>capacity || (pos+m-1)/256!=pos/256) throw std::invalid_argument("invalid verify span");
            if(logits) host.resize(m*(greedy?2:262144));
            int pairs[32];
            for(int t=0;t<m;t++) {
                if(candidates[t]<0 || candidates[t]>=262144) throw std::invalid_argument("invalid verify token");
                pairs[2*t]=candidates[t]; pairs[2*t+1]=pos+t;
            }
            for(int i=0;i<2;++i) {
                rad_check(rad_dev_set(i));
                check(hipMemcpy(ranks[i].b->verify_input,pairs,2*m*sizeof(int),hipMemcpyHostToDevice));
            }
        } else if(drafting || token!=next_token) {
            for(int i=0;i<2;++i) {
                rad_check(rad_dev_set(i));
                check(hipMemcpy(ranks[i].b->input,args,sizeof args,hipMemcpyHostToDevice));
            }
        }
        // Submit both ranks for each step before queuing the next step. Four
        // passes fit the 4096-packet rings, even with sparse attention enabled.
        for(int j=0;j<steps;++j) for(int i=0;i<2;++i) {
            rad_check(rad_dev_set(i));
            auto& ctx=ranks[i].aql;
            queue=reinterpret_cast<hipStream_t>(ctx.stream);
            // Slot zero is unused by multi-row verification; keep cache-fill
            // drafts there so an all-accepted step never evicts the proposal tape.
            const bool extra=verifying || (drafting && !logits);
            const bool multi=ctx.resident && pos<1024;
            const int kind=verifying?(lookup_cache?0:fused?1:logits?2:3):drafting?(logits?4:5):6;
            const int slot=multi?32+((pos/256)*7+kind)*16+m-1:m-1+(lookup_cache?16:0);
            auto& tape=(multi||extra)?ctx.verify_tapes[slot]:drafting?ctx.draft_tape:ctx.tape;
            auto& cached=(multi||extra)?ctx.verify_keys[slot]:drafting?ctx.draft_key:ctx.key;
            if(cached==key) {
                rad_check(rad::tape_play(tape,0,rad::tape_len(tape)));
            } else {
                if(tape) rad::tape_destroy(tape);
                tape=nullptr;
                rad_check(rad::tape_begin());
                try {
                    auto capture=worker(i);
                    while(!capture.handle.done()) capture.advance();
                } catch(...) { rad::tape_end(false); throw; }
                tape=rad::tape_end(true);
                if(!tape) throw std::runtime_error(std::string("capture failed: ")+rad_dev_last_error());
                cached=key;
                std::fprintf(stderr,"AQL %s rank %d: %d dispatches, bucket %d\n",verifying?"verify":drafting?"MTP":"target",i,rad::tape_len(tape),pos/256);
            }
        }
#else
        RankTask tasks[]={worker(0),worker(1)};
        while(!tasks[0].handle.done()) {
            for(int i=0;i<2;++i) {
                check(hipSetDevice(i));
                tasks[i].advance();
            }
            if(tasks[0].handle.done()!=tasks[1].handle.done()) throw std::runtime_error("TP2 collective mismatch");
            for(int i=0;i<2;++i) {
                check(hipSetDevice(i));
                check(hipStreamSynchronize(nullptr));
            }
        }
#endif
#ifdef NEMO_AQL
        for(int i=0;i<2;++i) {
            rad_check(rad_dev_set(i));
            rad_check(rad_stream_sync(ranks[i].aql.stream));
            if(verifying) {
                if(!logits) continue;
                if(greedy) {
                    if(!i) check(hipMemcpy(host.data(),ranks[i].b->peer,host.size()*sizeof(float),hipMemcpyDeviceToHost));
                } else for(int t=0;t<m;t++) {
                    auto& row=ranks[i].verify_rows[t];
                    check(hipMemcpy(host.data()+t*262144+i*131072,row.logits,131072*sizeof(float),hipMemcpyDeviceToHost));
                }
                continue;
            }
            if(logits && !greedy) check(hipMemcpy(host.data()+i*131072,ranks[i].b->logits,131072*sizeof(float),hipMemcpyDeviceToHost));
            if(greedy && !i) check(hipMemcpy(host.data(),drafting?ranks[i].b->peer:ranks[i].b->history+2*pos,host.size()*sizeof(float),hipMemcpyDeviceToHost));
        }
        if(drafting || verifying) { next_token=-1; return host; }
        next_token=greedy && host.back()>=0 && host.back()<262144 ? int(host.back()) : -1;
#endif
        this->pos+=steps; return host;
#else
        }
        ++pos; return {};
#endif
    }
};
GpuModel::GpuModel(const Weights& w,int cap):impl(new Impl(w,cap)) {}
GpuModel::~GpuModel(){delete impl;}
Vec GpuModel::step(int token,bool logits){
#ifdef NEMO_AQL
    if(impl->ranks[0].mtp && impl->pos) impl->step(token,false,false,1,impl->pos-1);
#endif
    return impl->step(token,logits);
}
#ifdef NEMO_AQL
void GpuModel::prefill(const std::vector<int>& prompt) {
    // Leave the final prompt token to the normal first decode step. The first
    // token has no previous target activation for the shifted MTP cache.
    if(prompt.empty() || impl->pos) throw std::invalid_argument("invalid prefill");
    const char* opt=std::getenv("NEMO_PREFILL_ROWS");
    int width=opt?std::atoi(opt):1;
    if(width<1 || width>16) throw std::invalid_argument("invalid prefill width");
    if(!impl->ranks[0].mtp) width=1;
    while(size_t(impl->pos)+1<prompt.size()) {
        int p=impl->pos;
        int m=std::min({width,impl->ranks[0].max_rows,int(prompt.size())-1-p,256-p%256});
        if(p>=2048) m=std::min(m,4); // bound sparse-index tape size
        if((!p && !std::getenv("NEMO_ALIGN_PROMPT")) || m<2) { step(prompt[p],false); continue; }
        std::vector<int> input(prompt.begin()+p,prompt.begin()+p+m);
        impl->step(input.front(),false,false,1,-1,input.data(),m);
        impl->device_commit=false;
        impl->pos+=m; // prompt_commit and shifted MTP append are in the same tape
    }
}
void GpuModel::prompt_vocab(const std::vector<int>& prompt) {
    auto& rank=impl->ranks[1];
    if(!rank.draft_map) return;
    if(impl->pos!=0) throw std::logic_error("prompt vocabulary after prefill");
    constexpr int slots=512;
    int base=2*rank.draft_rows-slots;
    std::vector<int> tail;
    for(int id:prompt) {
        if(id<0 || id>=262144) throw std::invalid_argument("invalid prompt token");
        if(id>=base && std::find(tail.begin(),tail.end(),id)==tail.end()) tail.push_back(id);
        if(tail.size()==slots) break;
    }
    for(int id=base;tail.size()<slots;id++) if(std::find(tail.begin(),tail.end(),id)==tail.end()) tail.push_back(id);
    const auto* src=reinterpret_cast<const U*>(impl->w.at("output.weight").data);
    std::vector<U> packed(slots*D);
    for(int i=0;i<slots;i++) std::copy_n(src+size_t(tail[i])*D,D,packed.data()+i*D);
    rad_check(rad_dev_set(rank.id));
    check(hipMemcpy(rank.draft_matrix+(rank.draft_rows-slots)*D,packed.data(),packed.size()*sizeof(U),hipMemcpyHostToDevice));
    check(hipMemcpy(rank.draft_map+rank.draft_rows-slots,tail.data(),slots*sizeof(int),hipMemcpyHostToDevice));
}
void GpuModel::reset_sequence(const char* config) {
    if(std::string(config).starts_with("peer")) {
        std::string mode=config;
        if(mode!="peer1" && mode!="peer2" && mode!="peer3" && mode!="peer3overlap")
            throw std::invalid_argument("invalid peer screen mode");
        impl->peer_blocks=mode[4]-'0';
        impl->overlap=mode=="peer3overlap";
    } else impl->gemv=ProjectionPlan::parse(config);
    // step() returns only after both queues complete. Preserve monotonically
    // increasing peer sequences; DSA entries are overwritten before first use.
    for(auto& rank:impl->ranks) {
        rad_check(rad_dev_set(rank.id));
        // Only the resident pipe uses an immutable plan across requests.
        bool multi=std::getenv("NEMO_BENCH_PIPE") && std::getenv("NEMO_BUCKET_CACHE") && std::string(config)=="peer3overlap";
        bool reuse=multi && rank.aql.resident;
        rank.aql.resident=multi;
        if(!reuse && (!std::getenv("NEMO_BENCH_PIPE") || !std::getenv("NEMO_KEEP_TAPES"))) {
            rank.aql.key=rank.aql.draft_key=-1;
            for(auto& k:rank.aql.verify_keys) k=-1;
        }
        for(int l=0;l<72;l++) if(hybrid_pattern[l]=='M')
            check(hipMemset(rank.states[l],0,sizeof(gdp_detail::State)));
        check(hipDeviceSynchronize());
    }
    impl->next_token=-1;
    impl->pos=0;
}
Vec GpuModel::greedy(int token,int steps){return impl->step(token,true,true,steps);}
int GpuModel::position() const { return impl->pos; }
Vec GpuModel::draft(int token,int offset,bool full) {
    if(!impl->ranks[0].mtp || impl->pos<1 || offset<0 || offset>4 || offset+2>impl->ranks[0].max_rows) throw std::invalid_argument("invalid draft");
    return impl->step(token,true,!full,1,impl->pos-1+offset);
}
Vec GpuModel::fused_greedy(int token,int depth) {
    if(!impl->ranks[0].mtp || depth<1 || depth>5) throw std::invalid_argument("bad fused depth");
    impl->device_commit=true;
    return impl->step(token,true,true,1,-1,&token,depth+1,true);
}
Vec GpuModel::verify_rows(const std::vector<int>& tokens,bool full,bool lookup_cache) {
    if(!impl->ranks[0].mtp || tokens.size()<2 || tokens.size()>size_t(impl->ranks[0].max_rows)) throw std::invalid_argument("invalid rows");
    impl->device_commit=!full;
    return impl->step(tokens.front(),true,!full,1,-1,tokens.data(),int(tokens.size()),false,lookup_cache);
}
void GpuModel::commit(const std::vector<int>& tokens,int used,int drafted) {
    if(!impl->ranks[0].mtp || used<1 || used>impl->ranks[0].max_rows || used>int(tokens.size()) || impl->pos+used>impl->capacity)
        throw std::invalid_argument("bad commit");
    // Fixed addresses keep captured pointers valid. Only the winning prefix
    // becomes the recurrent anchor; speculative KV suffixes are masked by pos.
    if(!impl->device_commit) for(auto& r:impl->ranks) {
        rad_check(rad_dev_set(r.id));
        check(hipMemcpy(r.anchors[0],r.anchors[used],32*sizeof(gdp_detail::State),hipMemcpyDeviceToDevice));
    }
    auto hidden=[&](int row){
        for(auto& r:impl->ranks) {
            rad_check(rad_dev_set(r.id));
            check(hipMemcpy(r.b->target,r.verify_rows[row].x,D*sizeof(float),hipMemcpyDeviceToDevice));
        }
    };
    for(int t=drafted;t<used;++t) {
        if(t) hidden(t-1);
        impl->step(tokens[t],false,false,1,impl->pos-1+t);
    }
    hidden(used-1);
    impl->pos+=used;
    impl->next_token=-1;
}
Vec GpuModel::speculate(int token,int depth,int& accepted,int& proposed) {
    if(!impl->ranks[0].mtp || depth<1 || depth>3) throw std::invalid_argument("invalid MTP depth");
    proposed=accepted=0;
    if(!impl->pos) return greedy(token);
    depth=std::min(depth,impl->capacity-impl->pos);
    int start=impl->pos-1;
    int ids[3], input=token;
    for(int j=0;j<depth;++j) {
        auto draft=impl->step(input,true,true,1,start+j);
        if(!std::isfinite(draft[0]) || !(draft[1]>=0 && draft[1]<262144)) throw std::runtime_error("invalid MTP prediction");
        ids[j]=input=int(draft[1]);
        ++proposed;
        if(input==2) break;
    }
    // Commit only verified prefixes. A miss terminates verification before the
    // rejected input could enter GDP. Stale draft rows are overwritten in order.
    Vec out;
    for(int j=0;j<proposed;++j) {
        auto target=greedy(token);
        out.insert(out.end(),target.begin(),target.end());
        if(target[1]!=ids[j]) break;
        token=ids[j]; ++accepted;
    }
    return out;
}
#endif
}
