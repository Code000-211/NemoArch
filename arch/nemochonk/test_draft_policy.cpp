// From rad/: c++ -std=c++20 -Iabi arch/nemochonk/test_draft_policy.cpp -o /tmp/test_draft_policy
#include "draft_policy.h"
#include <cassert>
#include <limits>

using nemochonk::DraftPolicy;

int main() {
    for (auto key : {"NEMO_DRAFT_DEPTH", "NEMO_DRAFT_STOP", "NEMO_DRAFT_MIN",
                     "NEMO_DRAFT_LAG", "NEMO_DRAFT_MATCH", "NEMO_DRAFT_HYBRID", "NEMO_COPY_DEPTH"}) unsetenv(key);
    const float weak[] = {0.1f};
    const float chain[] = {0.7f, 0.7f, 1.f};
    const int history[] = {1,2,3,4,5,6,7,8,90,91,92,1,2,3,4,5,6,7,8};
    DraftPolicy fixed(4);
    for (int i = 0; i < 20; ++i) fixed.feedback(0,4,false);
    assert(!fixed.adaptive() && !fixed.fallback() && fixed.depth(weak) == 4);
    assert(!fixed.hybrid() && fixed.lookup(history).empty());

    setenv("NEMO_DRAFT_DEPTH", "adaptive", 1);
    assert(!DraftPolicy(4).adaptive());
    setenv("NEMO_DRAFT_STOP", "0", 1);
    assert(!DraftPolicy(4).adaptive());
    setenv("NEMO_DRAFT_STOP", "0.55", 1);
    DraftPolicy p(4);
    assert(p.adaptive() && p.depth(weak) == 1 && p.depth(chain) == 2);
    assert(p.depth({}) == 4 && p.depth(std::span(chain).first(1)) == 4);
    const float invalid[] = {std::numeric_limits<float>::quiet_NaN(), 0};
    assert(p.depth(invalid) == 4);
    assert(DraftPolicy(0).depth(chain) == 0);
    for (int i = 0; i < 4; ++i) p.feedback(0, 3, false);
    assert(p.fallback() && p.depth({}) == 1);
    for (int i = 0; i < 8; ++i) p.feedback(0, 1, false);
    assert(!p.fallback() && p.depth({}) == 4);

    setenv("NEMO_DRAFT_LAG", "1", 1);
    assert(DraftPolicy(4).depth(chain) == 3);
    setenv("NEMO_DRAFT_MIN", "3", 1);
    assert(DraftPolicy(4).depth(weak) == 3);
    assert(DraftPolicy(2).depth(weak) == 2);
    setenv("NEMO_DRAFT_STOP", "0.5", 1);
    const float equal[] = {0.5f, 1.f, 0.f};
    assert(DraftPolicy(4).depth(equal) == 4);
    setenv("NEMO_DRAFT_STOP", "0.1junk", 1);
    assert(!DraftPolicy(4).adaptive() && DraftPolicy(4).depth(equal) == 4);

    setenv("NEMO_DRAFT_HYBRID", "1", 1);
    setenv("NEMO_DRAFT_DEPTH", "fixed", 1);
    DraftPolicy h(2);
    assert(h.hybrid() && !h.adaptive());
    auto ids = h.lookup(history);
    assert(ids.size() == 2 && ids[0] == 90 && ids[1] == 91);
    assert(h.lookup(std::span(history).first(18)).empty());
    assert(h.lookup({}).empty());
    for (int i = 0; i < 4; ++i) h.feedback(0, 2, true);
    assert(h.fallback() && h.lookup(history).empty() && h.depth(weak) == 2);
    for (int i = 0; i < 8; ++i) h.feedback(0, 2, false);
    assert(!h.fallback() && !h.lookup(history).empty());
    setenv("NEMO_COPY_DEPTH", "5", 1);
    DraftPolicy long_copy(2);
    assert(long_copy.lookup(history).size()==5 && long_copy.depth({})==2);
    unsetenv("NEMO_COPY_DEPTH");
    setenv("NEMO_DRAFT_MATCH", "2", 1);
    const int repeated[] = {1,2,3,1,2,4,1,2};
    assert(DraftPolicy(1).lookup(repeated)[0] == 4);
}
