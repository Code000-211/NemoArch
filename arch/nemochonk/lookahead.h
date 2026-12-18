#pragma once
#include <chrono>
#include <fstream>
#include <iostream>
#include <algorithm>
#include <vector>
namespace nemo {
// Autoregressive prompt lookup. A suffix may overlap itself; in that case
// repeat its period. Never use a target result outside the committed prefix.
inline int run_lookahead(GpuModel& gpu,std::vector<int> history,int count,int width,int minimum) {
    if(width<2 || width>16 || minimum<1 || minimum>256) throw std::invalid_argument("invalid lookahead");
    using Clock=std::chrono::steady_clock;
    int emitted=0,proposed=0,accepted=0,groups=0;
    std::vector<int> numeric(262144,-1), token(1000,-1);
    if(auto path=std::getenv("NEMO_NUMBERS")) {
        std::ifstream in(path);
        if(!in) throw std::invalid_argument("missing decimal token map");
        int v,id;
        while(in>>v>>id) { numeric.at(id)=v; token.at(v)=id; }
    }
    auto start=Clock::now();
    while(emitted<count) {
        int n=int(history.size()),pos=gpu.position();
        int span=std::min({width,count-emitted,256-pos%256});
        int best=minimum-1,period=0;
        if(span>1) for(int end=n-1;end>best;--end) {
            int k=0;
            while(k<end && k<256) {
                int a=history[n-1-k], b=history[end-1-k];
                if(a!=b && (numeric[a]<0 || numeric[b]<0)) break;
                ++k;
            }
            if(k>best) { best=k; period=n-end; if(k==256) break; }
        }
        std::vector<int> inputs{history.back()};
        if(period) for(int j=0;j<span-1;j++) {
            int at=n-period+j%period, id=history[at];
            // Infer decimal strides from corresponding slots in the previous
            // two periods; these are guesses, always independently verified.
            if(numeric[id]>=0 && at>=period && numeric[history[at-period]]>=0) {
                int step=numeric[id]-numeric[history[at-period]];
                int value=numeric[id]+(1+j/period)*step;
                if(value>=0 && value<1000 && token[value]>=0) id=token[value];
            }
            inputs.push_back(id);
            if(inputs.back()==2) break;
        }
        const int rows=int(inputs.size());
        auto winners=rows==1?gpu.greedy(inputs.front()):gpu.verify_rows(inputs,false);
        int used=0;
        for(int t=0;t<rows;t++) {
            if(!std::isfinite(winners[2*t]) || !(winners[2*t+1]>=0 && winners[2*t+1]<262144)) throw std::runtime_error("bad verify winner");
            int id=int(winners[2*t+1]);
            history.push_back(id); ++used;
            if(id==2 || t+1==rows || inputs[t+1]!=id) break;
        }
        // No neural draft KV required in lookup-only mode. Commit GDP and
        // retain target KV only through the last verified input position.
        if(rows>1) gpu.commit(inputs,used,used);
        ++groups; proposed+=rows-1; accepted+=used-1;
        for(int t=0;t<used;t++) {
            std::cout<<history[n+t]<<std::endl; ++emitted;
            if(history[n+t]==2) break;
        }
        if(history.back()==2) break;
    }
    double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
    std::cerr<<"lookup width="<<width<<" emitted="<<emitted<<" proposed="<<proposed<<" accepted="<<accepted<<" groups="<<groups<<" seconds="<<elapsed<<" tok/s="<<emitted/elapsed<<'\n';
    return 0;
}
}
