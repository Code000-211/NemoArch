#pragma once

#include "weights.h"
#include "gdp.h"
#include "dsa.h"
#include "ffn.h"
#include <array>
#include <cmath>
#include <stdexcept>
#include <string_view>

namespace nemo {

// params.json: E is stored under the preceding mixer's layer number.
inline constexpr std::string_view hybrid_pattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

// One state per sequence. The residual streams themselves are token-local.
struct ModelState {
    std::array<GDPState, 32> recurrent;
    std::array<DSAState, 8> attention;
};

struct WideResidual {
    std::array<Vec, 3> streams;

    explicit WideResidual(const Vec& embedding) {
        streams.fill(embedding);
    }

    static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

    Vec read(const Tensor& logits) const {
        if (logits.size() != streams.size())
            throw std::runtime_error("invalid residual read logits");
        Vec x(streams.front().size());
        for (size_t k = 0; k < streams.size(); ++k) {
            const float factor = sigmoid(logits[k]);
            for (size_t j = 0; j < x.size(); ++j)
                x[j] += factor * streams[k][j];
        }
        return x;
    }

    void write(const Weights& w, const std::string& port, const Vec& update) {
        const auto& logits = w.at(port + "writer.write_logit");
        const auto& retention = w.at(port + "writer.discount.retention_logit");
        if (logits.size() != streams.size() || retention.size() != streams.size() ||
            update.size() != streams.front().size())
            throw std::runtime_error("invalid residual update at " + port);
        for (size_t k = 0; k < streams.size(); ++k) {
            const float keep = 1.f - 0.1f * sigmoid(-retention[k]);
            const float gain = 2.f * sigmoid(logits[k]);
            auto& stream = streams[k];
            for (size_t j = 0; j < stream.size(); ++j)
                stream[j] = keep * stream[j] + gain * update[j];
        }
    }
};

// Prefill can skip the vocabulary projection for all but the last token.
inline Vec forward_hidden(const Weights& w, int token, ModelState& state) {
    const auto& table = w.at("tok_embeddings.weight");
    if (table.shape.size() != 2 || token < 0 || size_t(token) >= table.shape[0])
        throw std::out_of_range("invalid embedding token");
    Vec embedding(table.shape[1]);
    const size_t offset = size_t(token) * embedding.size();
    for (size_t i = 0; i < embedding.size(); ++i)
        embedding[i] = table[offset + i];
    WideResidual residual(embedding);

    size_t recurrent = 0, attention = 0;
    for (size_t i = 0; i < hybrid_pattern.size(); ++i) {
        const std::string p = "layers." + std::to_string(i) + ".";
        const bool dense_layer = hybrid_pattern[i] == '-';
        const bool shortcut = i + 1 < hybrid_pattern.size() && hybrid_pattern[i + 1] == 'E';

        // The routed experts observe the pre-mixer streams; the shared FFN
        // observes the mixer's write, through a different learned reader.
        Vec routed;
        if (shortcut)
            routed = rms(w, p + "shortcut_moe_pre_norm.weight",
                         residual.read(w.at(p + "shortcut_moe_reader.read_logit")));
        if (!dense_layer) {
            const auto port = p + "attention_connection.";
            const Vec x = rms(w, p + "attention_norm.weight",
                              residual.read(w.at(port + "reader.read_logit")));
            Vec update = hybrid_pattern[i] == 'M'
                ? gdp(w, p, x, state.recurrent.at(recurrent++))
                : dsa(w, p, x, state.attention.at(attention++));
            residual.write(w, port, update);
        }
        if (dense_layer || shortcut) {
            const auto port = p + "ffn_connection.";
            const Vec x = rms(w, p + "ffn_norm.weight",
                              residual.read(w.at(port + "reader.read_logit")));
            Vec update = shortcut ? moe(w, p, x, routed) : dense(w, p, x);
            residual.write(w, port, update);
        }
        if (shortcut) ++i; // the paired E has no separate weights
    }
    return rms(w, "norm.weight", residual.read(w.at("wide_residual_readout.read_logit")));
}

inline Vec forward(const Weights& w, int token, ModelState& state) {
    return linear(w, "output.weight", forward_hidden(w, token, state));
}

} // namespace nemo
