#pragma once
#include "weights.h"
namespace nemo {
struct GpuModel {
    struct Impl;
    Impl* impl;
    GpuModel(const Weights&, int capacity);
    GpuModel(const GpuModel&) = delete;
    GpuModel& operator=(const GpuModel&) = delete;
    ~GpuModel();
    Vec step(int token, bool logits);
#ifdef NEMO_AQL
    void reset_sequence(const char* config);
    void prefill(const std::vector<int>& prompt);
    void prompt_vocab(const std::vector<int>& prompt);
    Vec speculate(int token,int depth,int& accepted,int& proposed);
    Vec draft(int token,int offset,bool full);
    Vec fused_greedy(int token,int depth);
    Vec verify_rows(const std::vector<int>& tokens,bool full,bool lookup_cache=false);
    void commit(const std::vector<int>& tokens,int used,int drafted);
    int position() const;
    Vec greedy(int token,int steps=1); // interleaved max logit, global token ID
#endif
};
}
