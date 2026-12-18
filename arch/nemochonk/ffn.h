#pragma once

#include "weights.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace nemo {

inline void clamped_relu2(Vec& x) {
    for (float& v : x) {
        const float h = v <= 0.f ? 0.f : 16.f * std::tanh(v / 16.f);
        v = h * h;
    }
}

inline Vec mlp(const Weights& w, const std::string& p, const Vec& x) {
    Vec h = linear(w, p + "w1.weight", x);
    clamped_relu2(h);
    return linear(w, p + "w2.weight", h);
}

inline Vec dense(const Weights& w, const std::string& p, const Vec& x) {
    return mlp(w, p + "ffn.ffn.", x);
}

// MXFP4: pairs of E2M1 values, low nibble first, one E8M0 scale per 32 inputs.
inline Vec mxfp4_linear(const Weights& w, const std::string& name, const Vec& x) {
    const Tensor& q = w.at(name);
    const Tensor& scales = w.at(name + "_scale");
    const size_t blocks = x.size() / 32;
    if (q.dtype != "U8" || scales.dtype != "U8" || x.size() % 32 ||
        q.shape.size() != 2 || q.shape[1] != x.size() / 2 ||
        scales.shape.size() != 2 || scales.shape[0] != q.shape[0] || scales.shape[1] != blocks)
        throw std::runtime_error("invalid MXFP4 matrix: " + name);

    static constexpr float e2m1[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6,
                                      -0.f, -.5f, -1, -1.5f, -2, -3, -4, -6};
    static const auto e8m0 = [] {
        std::array<float, 256> table{};
        for (int i = 0; i < 255; ++i) table[i] = std::ldexp(1.f, i - 127);
        table[255] = std::numeric_limits<float>::quiet_NaN();
        return table;
    }();

    Vec out(q.shape[0]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if(out.size() * x.size() >= 1000000)
#endif
    for (size_t r = 0; r < out.size(); ++r) {
        float sum = 0.f;
        for (size_t b = 0; b < blocks; ++b) {
            const size_t i = r * blocks + b;
            const auto* packed = q.data + 16 * i;
            const float* input = x.data() + 32 * b;
            float dot = 0.f;
#ifdef _OPENMP
#pragma omp simd reduction(+:dot)
#endif
            for (int j = 0; j < 16; ++j) {
                const unsigned pair = packed[j];
                dot += e2m1[pair & 15] * input[2*j] + e2m1[pair >> 4] * input[2*j+1];
            }
            sum += dot * e8m0[scales.data[i]];
        }
        out[r] = sum;
    }
    return out;
}

inline Vec moe(const Weights& w, const std::string& p, const Vec& x, const Vec& shortcut) {
    constexpr size_t k = 10;
    Vec scores = linear(w, p + "gate.weight", shortcut);
    const Vec bias = values(w, p + "router_biases");
    if (scores.size() < k || scores.size() != bias.size())
        throw std::runtime_error("invalid router: " + p);

    // Score-space bias affects selection only, not the mixture weights.
    for (float& s : scores) s = 1.f / (1.f + std::exp(-s));
    std::vector<size_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), size_t{0});
    std::partial_sort(ids.begin(), ids.begin() + k, ids.end(), [&](size_t i, size_t j) {
        const float a = scores[i] + bias[i], b = scores[j] + bias[j];
        return a == b ? i < j : a > b;
    });
    ids.resize(k);
    float total = 0.f;
    for (size_t id : ids) total += scores[id];

    const Vec latent = linear(w, p + "routed_expert_down_proj.weight", shortcut);
    Vec combined(latent.size());
    for (size_t id : ids) {
        const std::string expert = p + "experts." + std::to_string(id) + ".";
        Vec h = mxfp4_linear(w, expert + "w1.weight", latent);
        clamped_relu2(h);
        Vec y = mxfp4_linear(w, expert + "w2.weight", h);
        if (y.size() != combined.size()) throw std::runtime_error("invalid expert: " + expert);
        const float weight = 3.16f * (scores[id] / total);
        for (size_t i = 0; i < y.size(); ++i) combined[i] += weight * y[i];
    }
    Vec norm = rms(w, p + "routed_expert_norm.weight", combined);
    Vec out = linear(w, p + "routed_expert_up_proj.weight", norm);
    const Vec shared = mlp(w, p + "shared_experts.", x);
    if (out.size() != shared.size()) throw std::runtime_error("invalid shared expert: " + p);
    for (size_t i = 0; i < out.size(); ++i) out[i] += shared[i];
    return out;
}

} // namespace nemo
