#pragma once

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <span>
#include <string_view>

#include "../../core/sched/draft_depth.h"

namespace nemochonk {

// One controller per sequence. All decisions are proposals; even a lookup hit
// goes through the runner's ordinary target verification and prefix commit.
class DraftPolicy {
    static std::string_view env(const char* key) {
        const char* value = std::getenv(key);
        return value ? value : "";
    }

    template<class T>
    static T number(const char* key, T fallback, T lo, T hi) {
        const auto text = env(key);
        T value{};
        const auto end = text.data() + text.size();
        const auto result = std::from_chars(text.data(), end, value);
        return result.ec == std::errc{} && result.ptr == end && value >= lo && value <= hi
            ? value : fallback;
    }

    // Four consecutive low-yield verifies (<25%) trigger eight cheaper
    // steps, then probe again. Don't train on the reduced-depth steps.
    struct Guard {
        int poor = 0;
        int cooldown = 0;
        void observe(int accepted, int proposed) {
            poor = 4LL * accepted < proposed ? poor + 1 : 0;
            if (poor == 4) {
                cooldown = 8;
                poor = 0;
            }
        }
    } model_, copy_;

    rad::DraftDepthCfg cfg_;
    bool hybrid_ = env("NEMO_DRAFT_HYBRID") == "1";
    int match_ = number("NEMO_DRAFT_MATCH", 8, 1, INT32_MAX);
    int lookup_max_ = number("NEMO_COPY_DEPTH", 0, 0, 5);

public:
    explicit DraftPolicy(int max_depth) {
        cfg_.on = env("NEMO_DRAFT_DEPTH") == "adaptive";
        cfg_.max = std::max(0, max_depth);
        cfg_.min = std::min(cfg_.max, number("NEMO_DRAFT_MIN", 1, 1, INT32_MAX));
        cfg_.lag = number("NEMO_DRAFT_LAG", 0, 0, INT32_MAX);
        cfg_.stop = number("NEMO_DRAFT_STOP", 0.0, 0.0, 1.0);
        // No inherited threshold from other drafters. Zero disables early stop.
        cfg_.on = cfg_.on && cfg_.stop > 0;
        cfg_.lawless = cfg_.max; // missing/unusable confidence: original fixed chain
    }

    bool adaptive() const { return cfg_.on; }
    bool hybrid() const { return hybrid_; }
    bool fallback() const { return model_.cooldown || copy_.cooldown; }

    // May also be called after each model draft: continue iff depth > made.
    // Unknown future rounds are optimistic. Never use a token's own mass
    // to decide whether to keep that token, only to gate later rounds.
    int depth(std::span<const float> top_probs) const {
        if (!adaptive() || cfg_.max == 0) return cfg_.max;
        if (model_.cooldown) return cfg_.min;
        rad::DraftDepthRow row;
        rad::draft_depth_begin(cfg_, &row, false);
        while (row.depth < cfg_.max) {
            const int j = row.depth + 1;
            const int need = rad::draft_depth_need(cfg_, j);
            if (need > 0) {
                const double p = size_t(need) <= top_probs.size() ? top_probs[need - 1] : 1.0;
                rad::draft_depth_observe(&row, need, p >= 0 && p <= 1 ? p : -1);
            }
            if (!rad::draft_depth_go(cfg_, &row, j)) break;
        }
        return row.depth;
    }

    // Borrow the continuation of the most recent earlier matching suffix.
    // Copy it before appending to committed (which may reallocate).
    std::span<const int> lookup(std::span<const int> committed) const {
        if (!hybrid_ || copy_.cooldown || !cfg_.max || committed.size() <= size_t(match_)) return {};
        const auto suffix = committed.last(match_);
        for (size_t i = committed.size() - match_; i > 0; --i) {
            if (std::equal(suffix.begin(), suffix.end(), committed.begin() + (i - 1))) {
                const auto tail = committed.subspan(i - 1 + match_);
                return tail.first(std::min(tail.size(), size_t(std::max(cfg_.max,lookup_max_))));
            }
        }
        return {};
    }

    // Once per completed verify; accepted excludes the target bonus token.
    void feedback(int accepted, int proposed, bool lookup_used) {
        if (proposed <= 0 || accepted < 0 || accepted > proposed) return;
        if (copy_.cooldown) --copy_.cooldown;
        else if (lookup_used && hybrid_) copy_.observe(accepted, proposed);
        if (model_.cooldown) --model_.cooldown;
        else if (!lookup_used && adaptive() && cfg_.min < cfg_.max) model_.observe(accepted, proposed);
    }
};

} // namespace nemochonk
