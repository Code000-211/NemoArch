#include "dsa.h"
#include <cassert>

using namespace nemo;

int main() {
    Weights w;
    std::vector<std::vector<uint16_t>> storage;
    auto add = [&](std::string key, std::vector<size_t> shape, Vec data) {
        auto& bits = storage.emplace_back();
        for (float v : data) {
            uint32_t word;
            std::memcpy(&word, &v, sizeof(word));
            bits.push_back(uint16_t(word >> 16));
        }
        Tensor t{shape, "BF16", reinterpret_cast<const uint8_t*>(bits.data())};
        assert(t.size() == data.size());
        w.tensors.emplace("layers.5.attention." + key, t);
    };
    add("wq.weight", {4,2}, {0,0,0,1, 0,0,0,-1});
    add("wk.weight", {2,2}, {1,0,0,1});
    add("wv.weight", {2,2}, {1,0,0,1});
    add("wo.weight", {2,4}, {1,0,0,0, 0,0,1,0});
    add("indexer.wk.weight", {2,2}, {1,0,0,1});
    add("indexer.wq_b.weight", {4,2}, {1,0,0,1, -1,0,0,-1});
    add("indexer.weights_proj.weight", {2,2}, {1,0,2,0});
    for (std::string norm : {"indexer.k_norm", "indexer.q_input_norm"}) {
        add(norm + ".weight", {2}, {1,1});
        add(norm + ".bias", {2}, {0,0});
    }

    DSAState state;
    const Vec first = dsa(w, "layers.5.", {1,0}, state);
    assert(first == Vec({1,1}));
    const Vec out = dsa(w, "layers.5.", {0,1}, state);
    const float expected = 1.f / (1.f + std::exp(1.f / std::sqrt(2.f)));
    assert(std::abs(out[0] - expected) < 1e-6f);
    assert(std::abs(out[1] - (1.f - expected)) < 1e-6f);
    assert(std::abs(state.index_keys[2] + 1.f) < 1e-5f);

    // Seed 2048 negative index keys. The heavier second index head should
    // prefer them to the new positive key, excluding the current value.
    DSAState full;
    for (int i = 0; i < 2048; ++i) {
        full.keys.insert(full.keys.end(), {0,1});
        full.values.insert(full.values.end(), {0,1});
        full.index_keys.insert(full.index_keys.end(), {-1,1});
    }
    const Vec sparse = dsa(w, "layers.5.", {1,0}, full);
    assert(sparse == Vec({0,0}));
    assert(full.keys.size() == 4098 && full.index_keys.size() == 4098);
}
