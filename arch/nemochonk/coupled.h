#pragma once
// Host-only adapter. Compile with -I<rad>/abi for the shared Spechub headers.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "../../plugin/spechub/rad_mtp_block.h"
#include "../../plugin/spechub/rad_mtp_traversal.h"

namespace nemo {
using Distribution = std::vector<double>;

// Apply the sampling filters before coupling. Q must have at most eight live
// tokens (Radiance's draft wire); P may use the entire vocabulary.
inline Distribution distribution(const std::vector<float>& logits, float temperature,
                                 int top_k, float top_p) {
    if (!std::isfinite(temperature) || temperature < 0 || top_k < 0 ||
        !(top_p > 0 && top_p <= 1)) throw std::invalid_argument("invalid sampler settings");
    std::vector<int> ids;
    for (size_t i = 0; i < logits.size(); ++i) {
        if (logits[i] == -INFINITY) continue;
        if (!std::isfinite(logits[i])) throw std::invalid_argument("invalid logit");
        ids.push_back(i);
    }
    if (ids.empty()) throw std::invalid_argument("empty sampling support");
    if (!temperature) top_k = 1;
    size_t n = top_k ? std::min(ids.size(), size_t(top_k)) : ids.size();
    auto better = [&](int a, int b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    };
    if (n == ids.size() && top_p == 1)
        std::iter_swap(ids.begin(), std::min_element(ids.begin(), ids.end(), better));
    else
        std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), better);
    Distribution d(logits.size());
    double sum = 0;
    for (size_t i = 0; i < n; ++i) {
        double w = i ? std::exp((double(logits[ids[i]]) - logits[ids[0]]) / temperature) : 1;
        d[ids[i]] = w;
        sum += w;
    }
    if (top_p < 1) {
        double cutoff = sum * top_p;
        sum = 0;
        for (size_t i = 0; i < n; ++i) {
            if (sum >= cutoff) d[ids[i]] = 0;
            else sum += d[ids[i]];
        }
    }
    for (size_t i = 0; i < n; ++i) d[ids[i]] /= sum;
    return d;
}

inline double uniform(uint64_t seed, uint64_t pos, uint64_t stream) {
    return rad_spechub_uniform(seed, pos, stream);
}
inline int draw(const Distribution& d, double u) {
    if (!(u >= 0 && u < 1)) throw std::invalid_argument("uniform outside [0,1)");
    int last = -1;
    double c = 0;
    for (size_t i = 0; i < d.size(); ++i) if (d[i] > 0) {
        last = i;
        c += d[i];
        if (u < c) return last;
    }
    if (last < 0) throw std::invalid_argument("empty distribution");
    return last;
}
inline double confidence(const Distribution& d) {
    return d.empty() ? 0 : *std::max_element(d.begin(), d.end());
}

struct VerifyResult { int accepted; int token; };
namespace coupled_detail {
struct Chain {
    std::vector<RadMtpCoupleState> states;
    std::vector<RadBlockRow> rows;
    int64_t width;
    int64_t vocab() const { return width; }
    const RadMtpCoupleState* state(int v) const {
        return size_t(v) < states.size() ? &states[v] : nullptr;
    }
    bool cand(int v, const int32_t** ids, const float** val, int64_t* n) const {
        *ids = rows[v].ids; *val = rows[v].val; *n = rows[v].n;
        return true;
    }
    int child(int v, int32_t token) const { return states[v].x == token ? v + 1 : -1; }
};
inline void validate(const Distribution& d, size_t width) {
    double sum = 0;
    for (double x : d) {
        if (!(x >= 0 && x <= 1)) throw std::invalid_argument("invalid probability");
        sum += x;
    }
    if (d.size() != width || std::abs(sum - 1) > 1e-9)
        throw std::invalid_argument("invalid distribution shape or mass");
}
} // namespace coupled_detail

// proposals[i] must be sampled from q[i] with an independent draft stream.
// p[i] predicts that same position; p.back() is the all-accepted bonus law.
inline VerifyResult verify(const std::vector<Distribution>& q, const std::vector<Distribution>& p,
                           const std::vector<int>& proposals, uint64_t seed, uint64_t pos,
                           const std::string& mode = "traversal") {
    if (q.size() > RAD_MTP_COUPLE_MAX_ROUNDS || proposals.size() != q.size() || p.size() != q.size()+1)
        throw std::invalid_argument("invalid coupled chain length");
    if (mode != "traversal" && mode != "block" && mode != "token")
        throw std::invalid_argument("unknown coupling mode");
    const int n = int(q.size());
    const int64_t width = p.back().size();
    coupled_detail::validate(p.back(), width);
    coupled_detail::Chain chain{{}, {}, width};
    chain.states.resize(n);
    std::vector<int32_t> ids(width);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::vector<float>> values(n);
    for (int i = 0; i < n; ++i) {
        coupled_detail::validate(q[i], width);
        coupled_detail::validate(p[i], width);
        auto& s = chain.states[i];
        s.draw.mode = 1; s.status = 1; s.round = i+1; s.x = proposals[i];
        std::fill_n(s.ids, 8, -1);
        values[i].reserve(width);
        for (int64_t j = 0; j < width; ++j) {
            if (q[i][j] > 0) {
                if (s.count == 8) throw std::invalid_argument("Spechub requires draft top-k <= 8");
                s.ids[s.count] = j;
                s.q[s.count++] = q[i][j];
            }
            // Log probabilities are logits up to a row constant. The native
            // verifiers consume FP32 and apply their own mass arithmetic.
            values[i].push_back(p[i][j] ? float(std::log(p[i][j])) : -INFINITY);
        }
        if (!rad_mtp_couple_state_valid(s, width)) throw std::invalid_argument("invalid draft state");
        chain.rows.push_back({ids.data(), values[i].data(), width, 0, 0});
        rad_mtp_block_scan(&chain.rows.back(), width);
    }
    int accepted = n;
    int32_t token = -1;
    if (n && mode == "traversal") {
        RadMtpTravOut out{};
        if (!rad_mtp_trav_walk(chain, 0, seed, pos, &out)) throw std::runtime_error("traversal failed");
        accepted = out.n - 1;
        if (out.has_y) token = out.y;
    } else if (n && mode == "block") {
        if (!rad_mtp_block_decide(chain.states.data(), chain.rows.data(), n, seed, pos, &accepted, &token))
            throw std::runtime_error("block verification failed");
    } else {
        for (int i = 0; i < n; ++i) {
            if (!rad_mtp_couple_decide(chain.states[i], ids.data(), values[i].data(), width, width,
                    uniform(seed, pos+i, RAD_SAMPLE_KEY_ACCEPT), uniform(seed, pos+i, RAD_SAMPLE_KEY_RESID), &token))
                throw std::runtime_error("token verification failed");
            if (token != proposals[i]) return {i, token};
        }
    }
    if (accepted == n) token = draw(p.back(), uniform(seed, pos+n, RAD_SAMPLE_KEY_RESID));
    if (token < 0) throw std::runtime_error("missing coupled correction");
    return {accepted, token};
}
} // namespace nemo
