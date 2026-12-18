#pragma once
#include "weights.h"
#include <cmath>
#include <stdexcept>

namespace nemo {

struct GDPState {
    Vec q_history, k_history, v_history; // channel-major, oldest sample first
    Vec matrix; // [head, value channel, key channel]
};

inline Vec gdp(const Weights& w, const std::string& p, const Vec& x, GDPState& state) {
    constexpr int H = 24, K = 128, V = 64, N = 3;
    const std::string a = p + "attention.";
    auto project = [&](const std::string& name, size_t width) {
        Vec y = linear(w, a + name + ".weight", x);
        if (y.size() != width) throw std::runtime_error(a + name + ": invalid GDP width");
        return y;
    };
    auto convolve = [&](const std::string& name, size_t width, Vec& history) {
        Vec y = project("w" + name, width);
        const auto& kernel = w.at(a + name + "_conv1d.weight");
        if (kernel.size() != 4 * width) throw std::runtime_error(a + "invalid GDP kernel");
        history.resize(3 * width);
        for (size_t i = 0; i < width; ++i) {
            float* h = history.data() + 3 * i;
            float z = h[0] * kernel[4*i] + h[1] * kernel[4*i+1]
                    + h[2] * kernel[4*i+2] + y[i] * kernel[4*i+3];
            h[0] = h[1]; h[1] = h[2]; h[2] = y[i];
            y[i] = z / (1.f + std::exp(-z));
        }
        return y;
    };
    Vec q = convolve("q", H*K, state.q_history);
    Vec k = convolve("k", N*H*K, state.k_history);
    Vec v = convolve("v", N*H*V, state.v_history);
    Vec beta = project("w_beta", N*H);
    Vec decay = project("w_decay", H);
    Vec gate = project("wo_gate", H*V);
    const auto& log_a = w.at(a + "decay.A_log");
    const auto& bias = w.at(a + "decay.dt_bias");
    const auto& norm = w.at(a + "o_norm.weight");
    if (log_a.size() != H || bias.size() != H || norm.size() != H*V)
        throw std::runtime_error(a + "invalid GDP gate or norm dimensions");

    auto normalize = [](float* z, float scale) {
        float ss = 0.f;
        for (int i = 0; i < K; ++i) ss += z[i] * z[i];
        scale /= std::sqrt(ss + 1e-6f);
        for (int i = 0; i < K; ++i) z[i] *= scale;
    };
    state.matrix.resize(H*V*K);
    Vec out(H*V);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (int h = 0; h < H; ++h) {
        const float dt = decay[h] + bias[h];
        const float softplus = dt > 20.f ? dt : std::log1p(std::exp(dt));
        const float alpha = std::exp(-std::exp(log_a[h]) * softplus);
        normalize(q.data() + h*K, 1.f / std::sqrt(float(K)));
        // Mistral Large 5 stores each head's three updates contiguously.
        for (int j = 0; j < N; ++j) {
            int u = h*N + j;
            normalize(k.data() + u*K, 1.f);
            beta[u] = 1.f / (1.f + std::exp(-beta[u]));
        }
        float ss = 0.f;
        for (int r = 0; r < V; ++r) {
            int row = h*V + r;
            float* s = state.matrix.data() + row*K;
            for (int i = 0; i < K; ++i) s[i] *= alpha;
            for (int j = 0; j < N; ++j) {
                int u = h*N + j;
                const float* key = k.data() + u*K;
                float pred = 0.f;
                for (int i = 0; i < K; ++i) pred += s[i] * key[i];
                float delta = beta[u] * (v[u*V+r] - pred);
                for (int i = 0; i < K; ++i) s[i] += delta * key[i];
            }
            float y = 0.f;
            for (int i = 0; i < K; ++i) y += s[i] * q[h*K+i];
            // Mamba2 gate precedes per-head RMS normalization.
            out[row] = y * (gate[row] / (1.f + std::exp(-gate[row])));
            ss += out[row] * out[row];
        }
        float inv = 1.f / std::sqrt(ss / V + 1e-5f);
        for (int i = h*V; i < (h+1)*V; ++i) out[i] *= inv * norm[i];
    }
    return linear(w, a + "wo.weight", out);
}

} // namespace nemo
