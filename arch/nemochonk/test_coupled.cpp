#include "coupled.h"
#include <cassert>
#include <iostream>

int main() {
    using namespace nemo;
    const Distribution a{1,0,0}, b{0,1,0}, c{0,0,1};
    assert(distribution({3,3,1},0,0,1) == a);
    assert(distribution({3,3,1},1,2,1) == Distribution({.5,.5,0}));
    assert(distribution({3,3,1},1,2,.5) == a);
    assert(confidence(b) == 1 && draw(b,0) == 1);
    for (auto mode : {"traversal", "block", "token"}) {
        auto empty = verify({}, {c}, {}, 17, 1, mode);
        assert(empty.accepted == 0 && empty.token == 2);
        auto all = verify({a,b}, {a,b,c}, {0,1}, 17, 1, mode);
        assert(all.accepted == 2 && all.token == 2);
        auto partial = verify({a,b}, {a,c,b}, {0,1}, 17, 1, mode);
        assert(partial.accepted == 1 && partial.token == 2);
        const Distribution q{.7,.3,0}, p{.2,.5,.3};
        int counts[3]{};
        constexpr int N = 30000;
        for (int seed = 0; seed < N; ++seed) {
            int x = draw(q, uniform(seed, 13, RAD_MTP_COUPLE_KEY_DRAFT));
            int y = draw(q, uniform(seed, 13, RAD_MTP_COUPLE_KEY_DRAFT+1));
            auto r = verify({q,q}, {p,p,c}, {x,y}, seed, 13, mode);
            ++counts[r.accepted ? x : r.token];
        }
        for (int j = 0; j < 3; ++j) assert(std::abs(counts[j]/double(N) - p[j]) < .015);
        std::cout << mode << " OK\n";
    }
}
