#include "gdp.h"
#include <map>

// A single active value row and key coordinate give a scalar reference for
// the full recurrent path, including the checkpoint's [head, update] packing.
int main() {
    using namespace nemo;
    Weights w;
    std::map<std::string, std::vector<uint16_t>> storage;
    auto tensor = [&](std::string name, size_t rows, size_t cols = 1) -> auto& {
        auto& buf = storage[name];
        buf.resize(rows*cols);
        w.tensors["attention." + name] = {{rows, cols}, "BF16",
            reinterpret_cast<const uint8_t*>(buf.data())};
        return buf;
    };
    constexpr uint16_t one = 0x3f80, two = 0x4000;
    constexpr int head = 1, row = head*64 + 7, key = head*128 + 9;
    tensor("wq.weight", 3072)[key] = one;
    tensor("q_conv1d.weight", 3072, 4)[4*key+3] = one;
    auto& k = tensor("wk.weight", 9216);
    auto& v = tensor("wv.weight", 4608);
    auto& kc = tensor("k_conv1d.weight", 9216, 4);
    auto& vc = tensor("v_conv1d.weight", 4608, 4);
    for (int j = 0; j < 3; ++j) {
        int ki = (head*3+j)*128+9, vi = (head*3+j)*64+7;
        k[ki] = kc[4*ki+3] = one;
        v[vi] = j == 1 ? two : one;
        vc[4*vi+3] = one;
        vc[4*vi] = two;
    }
    tensor("w_beta.weight", 72)[head*3+2] = one;
    tensor("w_decay.weight", 24);
    tensor("decay.dt_bias", 24);
    tensor("decay.A_log", 24);
    tensor("wo_gate.weight", 1536)[row] = one;
    tensor("o_norm.weight", 1536)[row] = two;
    tensor("wo.weight", 1, 1536)[row] = one;

    auto silu = [](double z) { return z / (1 + std::exp(-z)); };
    double q = silu(1) / std::sqrt(silu(1)*silu(1) + 1e-6);
    GDPState state;
    double s = 0;
    for (int t = 0; t < 5; ++t) {
        s *= 0.5;
        for (int j = 0; j < 3; ++j) {
            double beta = j == 2 ? silu(1) : 0.5;
            double value = silu((j == 1 ? 2 : 1) * (t >= 3 ? 3 : 1));
            s += beta * (value - s*q) * q;
        }
        double y = s*q/std::sqrt(128.) * silu(1);
        double expected = 2*y / std::sqrt(y*y/64 + 1e-5);
        Vec out = gdp(w, "", {1.f}, state);
        if (!(std::abs(state.matrix[row*128+9] - s) < 1e-5 &&
              std::abs(out.at(0) - expected) < 1e-5))
            throw std::runtime_error("GDP regression at token " + std::to_string(t));
    }
}
