// Diagnostic, single-sequence CPU runner for the Mistral 5 Nano Preview checkpoint.
#include "model.h"
#ifdef NEMO_GPU
#include "gpu.h"
#ifdef NEMO_AQL
#include "screen.h"
#include <sstream>
#include "speculative.h"
#include "lookahead.h"
#endif
#include <cstdlib>
#endif
#include "format/safetensors.h"
#include "util/json.h"
#include <charconv>
#include <fstream>
#include <iostream>
#include <map>
#include <chrono>

namespace {
struct Checkpoint {
    std::map<std::string, rad::SafeTensorsFile> shards;
    nemo::Weights weights;
    explicit Checkpoint(const std::string& dir) {
        std::ifstream file(dir + "/params.json");
        if (!file) throw std::runtime_error("cannot open params.json");
        const auto cfg = rad::Json::parse(file);
        const auto& moe = cfg.at("moe");
        if (cfg.at("hybrid_layer_pattern").get<std::string>() != nemo::hybrid_pattern ||
            cfg.at("dim").get<int>() != 3072 || cfg.at("vocab_size").get<int>() != 262144 ||
            cfg.at("gdp").at("num_householder").get<int>() != 3 ||
            cfg.at("dsa").at("topk").get<int>() != 2048 ||
            moe.at("num_experts").get<int>() != 512 || moe.at("num_experts_per_tok").get<int>() != 10 ||
            moe.at("expert_latent_dim").get<int>() != 768 ||
            !cfg.at("converted").at("PackMxfp4RoutedExperts").get<bool>())
            throw std::runtime_error("unsupported architecture: expected Nano 95B A7B Preview MXFP4");
        std::unordered_map<std::string,std::string> index;
        if (rad::st_load_index(dir+"/consolidated.safetensors.index.json", &index) != RAD_OK || index.empty())
            throw std::runtime_error("invalid checkpoint index");
        for (const auto& [key, shard] : index) {
            if (shard.find('/') != std::string::npos || !shard.ends_with(".safetensors"))
                throw std::runtime_error("invalid shard filename");
            auto [it, fresh] = shards.try_emplace(shard);
            if (fresh && it->second.open(dir+"/"+shard) != RAD_OK)
                throw std::runtime_error("cannot load " + shard);
            auto t = it->second.find(key);
            if (!t || (t->dtype!=RAD_BF16 && t->dtype!=RAD_F32 && t->dtype!=RAD_U8))
                throw std::runtime_error("invalid tensor: " + key);
            weights.tensors.emplace(key, nemo::Tensor{{t->shape.begin(),t->shape.end()},t->dtype_str,t->data});
        }
        std::cerr << weights.tensors.size() << " tensors mapped in " << shards.size() << " shards\n";
    }
};
int number(std::string_view s, int max) {
    int n = 0;
    auto [p, ec] = std::from_chars(s.data(), s.data()+s.size(), n);
    if (ec != std::errc{} || p != s.data()+s.size() || n < 0 || n > max)
        throw std::invalid_argument("invalid number: " + std::string(s));
    return n;
}
}
int main(int argc, char** argv) try {
    if (argc < 4) {
        std::cerr << "usage: rad-nemochonk DIR COUNT TOKEN_ID...\n";
        return 2;
    }
    int count = number(argv[2],1048576);
    if (!count || count + argc - 3 > 1048576) throw std::invalid_argument("invalid sequence length");
    std::vector<int> prompt;
    for (int i=3;i<argc;++i) prompt.push_back(number(argv[i],262143));
    Checkpoint ckpt(argv[1]);
    nemo::ModelState state;
#ifdef NEMO_GPU
#ifdef NEMO_AQL
    if(std::getenv("NEMO_BENCH_PIPE")) {
        nemo::GpuModel resident(ckpt.weights,8192);
        std::cout<<"ready"<<std::endl;
        for(std::string line;std::getline(std::cin,line);) {
            std::istringstream in(line);
            int limit,id;
            if(!(in>>limit) || limit<=0 || limit>8192) throw std::invalid_argument("bad limit");
            std::vector<int> input;
            while(in>>id) input.push_back(id);
            if(input.empty() || input.size()+limit-1>8192) throw std::invalid_argument("bad input");
            resident.reset_sequence("peer3overlap");
            resident.prompt_vocab(input);
            resident.prefill(input);
            if(std::getenv("NEMO_MTP")) {
                nemo::run_speculative(resident,input,limit,number(std::getenv("NEMO_MTP"),5));
                std::cout<<"end"<<std::endl;
                continue;
            }
            id=input.back();
            for(int j=0;j<limit;) {
                auto result=resident.greedy(id,std::min(4,limit-j));
                for(size_t t=0;t<result.size();t+=2) {
                    if(!std::isfinite(result[t])) throw std::runtime_error("invalid logits");
                    id=int(result[t+1]); ++j;
                    std::cout<<id<<std::endl;
                    if(id==2) break;
                }
                if(id==2) break;
            }
            std::cout<<"end"<<std::endl;
        }
        return 0;
    }
#endif
    nemo::GpuModel gpu(ckpt.weights,int(prompt.size())+count-1);
#ifdef NEMO_AQL
    gpu.prompt_vocab(prompt);
    const int depth=std::getenv("NEMO_MTP")?number(std::getenv("NEMO_MTP"),5):0;
    if(depth>3 && std::getenv("NEMO_SERIAL_MTP")) throw std::invalid_argument("serial depth exceeds 3");
    int accepted=0,proposed=0;
    if(depth && (std::getenv("NEMO_SCREEN") || std::getenv("NEMO_COMPARE_CPU") || std::getenv("NEMO_LOGITS")))
        throw std::invalid_argument("MTP requires greedy mode without diagnostic flags");
    if(std::getenv("NEMO_SCREEN")) return nemo::screen(gpu,prompt,count);
    if(std::getenv("NEMO_STOP_SWEEP")) {
        if(depth!=3 || std::getenv("NEMO_VERIFY_DUMP")) throw std::invalid_argument("sweep requires depth 3 without dump");
        setenv("NEMO_BUDGET_MS","0",1);
        std::vector<std::string> cases={"1","2","3","0.15","0.35","0.55","0.70","0.80","0.90","0.95","0.99"};
        std::mt19937 rng(1701);
        std::shuffle(cases.begin(),cases.end(),rng);
        auto run=[&](const std::string& key,int round){
            bool fixed=key.size()==1;
            setenv("NEMO_DRAFT_DEPTH",fixed?"fixed":"adaptive",1);
            setenv("NEMO_DRAFT_STOP",fixed?"0":key.c_str(),1);
            gpu.reset_sequence("peer3overlap");
            for(size_t j=0;j+1<prompt.size();++j) gpu.step(prompt[j],false);
            std::cerr<<"sweep "<<round<<' '<<key<<'\n';
            nemo::run_speculative(gpu,prompt,count,fixed?number(key,3):3);
            std::cout<<"end"<<std::endl;
        };
        run("3",-1);
        for(int round=0;round<2;++round) {
            for(const auto& key:cases) run(key,round);
            std::reverse(cases.begin(),cases.end());
        }
        return 0;
    }
#endif
    bool compare=std::getenv("NEMO_COMPARE_CPU")!=nullptr;
    std::ofstream dump;
    if(const char* path=std::getenv("NEMO_LOGITS")) {
        dump.exceptions(std::ios::failbit|std::ios::badbit);
        dump.open(path,std::ios::binary);
    }
#ifdef NEMO_AQL
    if(!compare) gpu.prefill(prompt);
    else
#endif
    for (size_t i=0;i+1<prompt.size();++i) {
        gpu.step(prompt[i],false);
        if(compare) nemo::forward_hidden(ckpt.weights,prompt[i],state);
    }
#else
    for (size_t i=0;i+1<prompt.size();++i) nemo::forward_hidden(ckpt.weights,prompt[i],state);
#endif
    int token = prompt.back();
#ifdef NEMO_AQL
    if(const char* window=std::getenv("NEMO_LOOKAHEAD")) {
        if(!depth || (std::getenv("NEMO_TEMP") && std::stof(std::getenv("NEMO_TEMP"))!=0))
            throw std::invalid_argument("lookahead needs MTP allocation and greedy mode");
        return nemo::run_lookahead(gpu,prompt,count,number(window,16),std::getenv("NEMO_DRAFT_MATCH")?number(std::getenv("NEMO_DRAFT_MATCH"),256):3);
    }
    if(depth && !std::getenv("NEMO_SERIAL_MTP")) return nemo::run_speculative(gpu,prompt,count,depth);
    const char* group=std::getenv("NEMO_REPLAY_GROUP");
    const int batch=group?number(group,4):1;
    if(batch<1) throw std::invalid_argument("NEMO_REPLAY_GROUP must be 1..4");
#endif
    for (int i=0;i<count;++i) {
        const auto start = std::chrono::steady_clock::now();
#ifdef NEMO_GPU
#ifdef NEMO_AQL
        if(!compare && !dump.is_open()) {
            int hits=0,tries=0;
            auto result=depth?gpu.speculate(token,std::min(depth,count-i),hits,tries):gpu.greedy(token,std::min(batch,count-i));
            accepted+=hits; proposed+=tries;
            double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
            int emitted=0;
            for(size_t j=0;j<result.size();j+=2) {
                if(!std::isfinite(result[j]) || !(result[j+1]>=0 && result[j+1]<262144))
                    throw std::runtime_error("invalid GPU argmax");
                token=int(result[j+1]);
                std::cout << token << std::endl;
                ++emitted;
                if(token==2) break;
            }
            if(depth && (token==2 || i+emitted==count)) std::cerr << "MTP accepted=" << accepted << " proposed=" << proposed << '\n';
            if(!depth && batch==1) std::cerr << "step " << i << ": " << elapsed << " s, max logit " << result[0] << '\n';
            else std::cerr << "group " << emitted << ": " << elapsed << " s\n";
            i+=emitted-1;
            if(token==2) break;
            continue;
        }
#endif
        auto logits=gpu.step(token,true);
        if(dump.is_open()) dump.write(reinterpret_cast<const char*>(logits.data()),logits.size()*sizeof(float));
        if(compare) {
            auto ref=nemo::forward(ckpt.weights,token,state);
            double ss=0, energy=0;
            for(size_t j=0;j<ref.size();++j) {
                double d=ref[j]-logits.at(j);
                ss+=d*d; energy+=double(ref[j])*ref[j];
            }
            std::cerr << "CPU top1=" << (std::max_element(ref.begin(),ref.end())-ref.begin())
                      << " relative L2=" << std::sqrt(ss/energy) << '\n';
        }
#else
        auto logits = nemo::forward(ckpt.weights,token,state);
#endif
        if (logits.size()!=262144 || !std::all_of(logits.begin(),logits.end(),[](float v){return std::isfinite(v);}))
            throw std::runtime_error("invalid logits");
        token = int(std::max_element(logits.begin(),logits.end()) - logits.begin());
        std::cout << token << std::endl;
        std::cerr << "step " << i << ": " << std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()
                  << " s, max logit " << logits[token] << '\n';
        if (token==2) break;
    }
} catch (const std::exception& e) {
    std::cerr << "rad-nemochonk: " << e.what() << '\n';
    return 1;
}
