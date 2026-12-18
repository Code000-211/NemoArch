#pragma once
#include "draft_policy.h"
#include "coupled.h"
#include <chrono>
#include <iostream>
#include <fstream>
namespace nemo {
inline int run_speculative(GpuModel& gpu,std::vector<int> history,int count,int depth) {
    auto option=[](const char* name,const char* def){auto v=std::getenv(name);return std::string(v?v:def);};
    const float temperature=std::stof(option("NEMO_TEMP","0"));
    const bool sample=temperature!=0;
    const auto mode=option("NEMO_VERIFY","traversal");
    if(mode!="token" && mode!="block" && mode!="traversal") throw std::invalid_argument("invalid NEMO_VERIFY");
    const uint64_t seed=std::stoull(option("NEMO_SEED","42"));
    const int topk=std::stoi(option("NEMO_TOP_K","0"));
    const float topp=std::stof(option("NEMO_TOP_P","1"));
    nemochonk::DraftPolicy policy(depth);
    std::ofstream dump;
    if(auto path=std::getenv("NEMO_VERIFY_DUMP")) {
        dump.exceptions(std::ios::badbit|std::ios::failbit);
        dump.open(path,std::ios::binary);
    }
    auto record=[&](const Vec& scores,int rows){
        if(dump.is_open()) dump.write(reinterpret_cast<const char*>(scores.data()),size_t(rows)*262144*sizeof(float));
    };
    int emitted=0,accepted=0,proposed=0,lookups=0,groups=0;
    auto emit=[&](int id){history.push_back(id); ++emitted; std::cout<<id<<std::endl;};
    // A positive budget opts into a one-way switch. Never resume the drafter
    // after a target-only run: the draft KV prefix would be incomplete.
    const double budget=std::stod(option("NEMO_BUDGET_MS","0"));
    if(!std::isfinite(budget) || budget<0) throw std::invalid_argument("invalid token budget");
    bool bypass=false;
    int measured=0;
    double milliseconds=0;
    using Clock=std::chrono::steady_clock;
    while(emitted<count) {
        const auto start=Clock::now();
        int before=emitted, pos=gpu.position();
        int limit=std::min({depth,count-emitted-1,255-pos%256});
        if(bypass && !sample) {
            auto tokens=gpu.greedy(history.back(),std::min(4,count-emitted));
            for(size_t t=0;t<tokens.size();t+=2) {
                if(!std::isfinite(tokens[t]) || !(tokens[t+1]>=0 && tokens[t+1]<262144)) throw std::runtime_error("invalid target result");
                emit(int(tokens[t+1]));
                if(history.back()==2) break;
            }
        } else if(bypass || !pos || !limit) {
            auto scores=gpu.step(history.back(),true);
            record(scores,1);
            emit(draw(distribution(scores,temperature,topk,topp),uniform(seed,pos,RAD_SAMPLE_KEY_RESID)));
        } else {
            std::vector<int> inputs{history.back()},ids;
            std::vector<Distribution> q;
            std::vector<float> probs;
            auto hit=policy.lookup(history);
            bool lookup=!hit.empty();
            if(lookup) {
                ++lookups;
                if(!sample) limit=std::min(count-emitted-1,255-pos%256);
                limit=std::min(limit,int(hit.size()));
            }
            Vec result;
            const bool fused=!lookup && !sample && !dump.is_open() && pos%256 &&
                (!policy.adaptive() || limit==1) && option("NEMO_FUSED_MTP","1")=="1" && option("NEMO_LM_HEAD","bf16")=="bf16";
            if(fused) {
                result=gpu.fused_greedy(inputs.front(),limit);
                for(int j=0;j<limit;++j) {
                    int id=int(result[2*(limit+1)+j]);
                    ids.push_back(id); inputs.push_back(id);
                }
            } else for(int j=0;j<limit;++j) {
                int next;
                if(lookup) {
                    next=hit[j];
                    if(sample) {q.emplace_back(262144,0.); q.back()[next]=1;}
                } else {
                    auto draft=gpu.draft(inputs.back(),j,sample);
                    if(sample) {
                        auto law=distribution(draft,temperature,8,1.f);
                        probs.push_back(float(confidence(law)));
                        next=draw(law,uniform(seed,pos,RAD_MTP_COUPLE_KEY_DRAFT+j));
                        q.push_back(std::move(law));
                    } else {
                        if(!std::isfinite(draft[0]) || !(draft[1]>=0 && draft[1]<262144)) throw std::runtime_error("invalid draft result");
                        probs.push_back(draft[0]);
                        next=int(draft[1]);
                    }
                }
                inputs.push_back(next);ids.push_back(next);
                if(next==2 || (!lookup && int(ids.size())>=policy.depth(probs))) break;
            }
            // Speculative cache suffixes are masked and overwritten at the
            // next draft position, exactly like the target's causal KV cache.
            const bool fill=lookup && !sample && option("NEMO_LOOKUP_CACHE","0")=="1";
            if(!fused) result=gpu.verify_rows(inputs,sample || dump.is_open(),fill);
            Vec winners;
            if(dump.is_open() && !sample) {
                for(size_t t=0;t<inputs.size();++t) {
                    auto a=result.begin()+262144*t;
                    auto best=std::max_element(a,a+262144);
                    winners.insert(winners.end(),{*best,float(best-a)});
                }
            }
            int n=int(ids.size()),keep=0,correction=-1;
            if(sample) {
                std::vector<Distribution> p;
                for(int t=0;t<=n;++t) {
                    auto first=result.begin()+t*262144;
                    p.push_back(distribution(Vec(first,first+262144),temperature,topk,topp));
                }
                auto decision=verify(q,p,ids,seed,pos,mode);
                keep=decision.accepted; correction=decision.token;
            } else {
                const auto& pairs=dump.is_open()?winners:result;
                for(int t=0;t<=n;++t) {
                    if(!std::isfinite(pairs[2*t]) || !(pairs[2*t+1]>=0 && pairs[2*t+1]<262144)) throw std::runtime_error("invalid verify result");
                    correction=int(pairs[2*t+1]);
                    if(t==n || correction!=ids[t]) break;
                    ++keep;
                }
            }
            if(keep<0 || keep>n || correction<0 || correction>=262144) throw std::runtime_error("invalid verify decision");
            record(result,keep+(keep && ids[keep-1]==2?0:1));
            gpu.commit(inputs,keep+1,fill?keep+1:lookup?0:n);
            policy.feedback(keep,n,lookup);
            proposed+=n;accepted+=keep;++groups;
            for(int i=0;i<keep;++i) { emit(ids[i]); if(ids[i]==2) break; }
            if(history.back()!=2) emit(correction);
        }
        double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        if(!bypass && budget>0 && !dump.is_open() && pos && limit && groups>2) {
            measured+=emitted-before;
            milliseconds+=elapsed*1000;
            if(measured>=12) {
                if(milliseconds>budget*measured) {
                    std::cerr<<"MTP fallback at "<<emitted<<": "<<milliseconds/measured<<" ms/token, budget "<<budget<<'\n';
                    bypass=true;
                }
                measured=0; milliseconds=0;
            }
        }
        std::cerr<<"group "<<emitted-before<<": "<<elapsed<<" s\n";
        if(history.back()==2) break;
    }
    std::cerr<<"MTP mode="<<(sample?mode:"greedy")<<" accepted="<<accepted<<" proposed="<<proposed<<" verifies="<<groups<<" lookup="<<lookups<<'\n';
    return 0;
}
}
