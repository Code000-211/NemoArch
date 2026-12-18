#pragma once
#include "weights.h"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace nemo {

struct DSAState {
    Vec keys, values, index_keys; // One contiguous row per token in each cache.
};

inline Vec index_layer_norm(const Weights& w, const std::string& p, Vec x) {
    const Vec gain = values(w, p + ".weight"), bias = values(w, p + ".bias");
    if (gain.size() != x.size() || bias.size() != x.size())
        throw std::runtime_error("invalid LayerNorm shape: " + p);
    const float mean = std::accumulate(x.begin(), x.end(), 0.0) / x.size();
    float sum = 0;
    for (float& v : x) {
        v -= mean;
        sum += v * v;
    }
    const float inv = 1.f / std::sqrt(sum / x.size() + 1e-6f);
    for (size_t i = 0; i < x.size(); ++i) x[i] = x[i] * inv * gain[i] + bias[i];
    return x;
}

inline float dsa_dot(const float* a, const float* b, size_t n) {
    float sum = 0;
    for (size_t i = 0; i < n; ++i) sum += a[i] * b[i];
    return sum;
}

inline Vec dsa(const Weights& w, const std::string& p, const Vec& x, DSAState& state) {
    const std::string a = p + "attention.", idx = a + "indexer.";
    const Vec q = linear(w, a + "wq.weight", x);
    const Vec k = linear(w, a + "wk.weight", x);
    const Vec v = linear(w, a + "wv.weight", x);
    const Vec ik = index_layer_norm(w, idx + "k_norm", linear(w, idx + "wk.weight", x));
    const size_t d = k.size(), di = ik.size();
    if (!d || !di || v.size() != d || q.size() % d)
        throw std::runtime_error("invalid MQA projection shape: " + a);
    state.keys.insert(state.keys.end(), k.begin(), k.end());
    state.values.insert(state.values.end(), v.begin(), v.end());
    state.index_keys.insert(state.index_keys.end(), ik.begin(), ik.end());

    constexpr size_t topk = 2048;
    const size_t n = state.keys.size() / d;
    std::vector<size_t> rows(n);
    std::iota(rows.begin(), rows.end(), size_t{0});
    if (n > topk) {
        // The checkpoint uses several weighted index heads, with no RoPE.
        // The common positive score scale does not affect the top-k set.
        const Vec iq = linear(w, idx + "wq_b.weight", index_layer_norm(w, idx + "q_input_norm", x));
        const Vec weights = linear(w, idx + "weights_proj.weight", x);
        if (iq.size() != weights.size() * di)
            throw std::runtime_error("invalid indexer projection shape: " + idx);
        Vec scores(n);
        for (size_t t = 0; t < n; ++t) {
            for (size_t h = 0; h < weights.size(); ++h) {
                float s = dsa_dot(iq.data() + h * di, state.index_keys.data() + t * di, di);
                scores[t] += weights[h] * std::max(0.f, s);
            }
        }
        std::nth_element(rows.begin(), rows.begin() + topk, rows.end(), [&](size_t i, size_t j) {
            return scores[i] == scores[j] ? i < j : scores[i] > scores[j];
        });
        rows.resize(topk);
        std::sort(rows.begin(), rows.end());
    }

    // All query heads share one K/V head and the same selected causal rows.
    const float scale = 1.f / std::sqrt(float(d));
    Vec out(q.size()), prob(rows.size());
    for (size_t h = 0; h < q.size(); h += d) {
        for (size_t i = 0; i < rows.size(); ++i)
            prob[i] = scale * dsa_dot(q.data() + h, state.keys.data() + rows[i] * d, d);
        const float peak = *std::max_element(prob.begin(), prob.end());
        float total = 0;
        for (float& s : prob) {
            s = std::exp(s - peak);
            total += s;
        }
        for (size_t i = 0; i < rows.size(); ++i) {
            const float* value = state.values.data() + rows[i] * d;
            const float weight = prob[i] / total;
            for (size_t j = 0; j < d; ++j) out[h + j] += weight * value[j];
        }
    }
    return linear(w, a + "wo.weight", out);
}

} // namespace nemo
