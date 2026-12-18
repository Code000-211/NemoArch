#pragma once
#include <random>
#include <fstream>
#include <cstring>
#include <chrono>
#include <iostream>
#include "gpu.h"
namespace nemo {
// End-to-end AQL application screening. Not an isolated kernel benchmark.
inline int screen(GpuModel& gpu,const std::vector<int>& prompt,int count) {
    if(count<16 || count>512) throw std::invalid_argument("screen: specify 16..512 generated tokens");
    std::vector<std::string> cases;
    const std::string mode=std::getenv("NEMO_SCREEN");
    if(mode=="exact") {
        cases={"peer3overlap"};
    } else if(mode=="peers") {
        cases={"peer3","peer1","peer2","peer3overlap"};
    } else if(mode=="finalists") {
        cases={"24x8:ref","24x8","24x8:dense=24x4","24x8:head=24x2:dense=24x4",
               "24x8:head=24x2:dense=24x4:ref","24x8:dense=24x4:gdp=24x2"};
    } else if(mode=="roles") {
        cases={"24x8:ref","24x8"};
        for(auto role:{"gdp","head","dense","shared"})
            for(auto shape:{"24x2","24x4","8x8"})
                cases.push_back(std::string("24x8:")+role+"="+shape);
    } else {
        for(int u:{4,8,12,24}) for(int waves:{8,4,2})
            cases.push_back(std::to_string(u)+"x"+std::to_string(waves));
    }
    auto init=[&](const std::string& config){
        gpu.reset_sequence(config.c_str());
        for(size_t j=0;j+1<prompt.size();++j) gpu.step(prompt[j],false);
        return prompt.back();
    };
    std::vector<Vec> reference;
    if(mode=="exact") {
        const char* path=std::getenv("NEMO_REFERENCE");
        if(!path) throw std::invalid_argument("provide a 16-step reference dump");
        std::ifstream in(path,std::ios::binary);
        reference.resize(16,Vec(262144));
        for(auto& row:reference) if(!in.read(reinterpret_cast<char*>(row.data()),row.size()*sizeof(float)))
            throw std::runtime_error("invalid reference");
        if(in.peek()!=EOF) throw std::runtime_error("unexpected reference length");
    }
    std::vector<std::string> passed;
    for(auto& config:cases) {
        int token=init(config);
        bool match=true;
        for(int j=0;j<16;++j) {
            auto scores=gpu.step(token,true);
            if(!std::all_of(scores.begin(),scores.end(),[](float v){return std::isfinite(v);}))
                throw std::runtime_error("nonfinite logits in "+config);
            token=int(std::max_element(scores.begin(),scores.end())-scores.begin());
            if(mode!="exact" && config==cases.front()) reference.push_back(std::move(scores));
            else if(std::memcmp(scores.data(),reference.at(j).data(),scores.size()*sizeof(float))) {
                match=false; break;
            }
        }
        if(match) passed.push_back(config);
        std::cout << "check," << config << ',' << match << std::endl;
    }
    if(passed.empty()) throw std::runtime_error("reference mismatch");
    using Clock=std::chrono::steady_clock;
    std::vector<int> expected;
    auto run=[&](const std::string& config,int round) {
        int token=init(config);
        std::vector<int> ids;
        ids.reserve(count);
        auto start=Clock::now();
        while(int(ids.size())<count) {
            auto output=gpu.greedy(token,std::min(4,count-int(ids.size())));
            for(size_t j=0;j<output.size();j+=2) {
                if(!std::isfinite(output[j]) || !(output[j+1]>=0 && output[j+1]<262144))
                    throw std::runtime_error("invalid greedy result");
                token=int(output[j+1]); ids.push_back(token);
            }
        }
        double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
        if(round<0) {
            expected=ids;
            if(mode=="exact") {
                std::cout << "ids";
                for(int id:ids) std::cout << ',' << id;
                std::cout << std::endl;
            }
        }
        if(ids!=expected) throw std::runtime_error("greedy mismatch in "+config);
        std::cout << "decode," << config << ',' << round << ',' << count << ',' << elapsed << ',' << count/elapsed << std::endl;
    };
    run(cases.front(),-1);
    std::mt19937 rng(1701);
    std::shuffle(passed.begin(),passed.end(),rng);
    for(int round=0;round<((mode=="finalists" || mode=="peers")?4:2);++round) {
        for(auto& config:passed) run(config,round);
        std::reverse(passed.begin(),passed.end());
    }
    return 0;
}
}
