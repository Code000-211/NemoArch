#include "ffn.h"

using namespace nemo;

static void check(float actual, double expected) {
    if (!(std::abs(actual - expected) < 2e-6 * (1 + std::abs(expected))))
        throw std::runtime_error(std::to_string(actual) + " != " + std::to_string(expected));
}

int main() {
    Weights w;
    // Two blocks per row. Exercise both nibbles, sign, and independent scales.
    std::vector<uint8_t> packed(64), scales{126, 128, 127, 125};
    packed[0] = 0xf1;
    packed[16] = 0x32;
    packed[32] = 0x45;
    packed[48] = 0xe7;
    w.tensors["q"] = {{2, 32}, "U8", packed.data()};
    w.tensors["q_scale"] = {{2, 2}, "U8", scales.data()};
    Vec input(64);
    input[0] = 1; input[1] = 2; input[32] = 3; input[33] = 4;
    const Vec product = mxfp4_linear(w, "q", input);
    check(product[0], (.5 - 12) * .5 + (3 + 6) * 2);
    check(product[1], 3 + 4 + (18 - 16) * .25);

    constexpr uint16_t one = 0x3f80;
    const uint16_t identity[] = {one, 0, 0, one};
    auto matrix = [&](const std::string& name, size_t rows, size_t cols, const uint16_t* data) {
        w.tensors[name] = {{rows, cols}, "BF16", reinterpret_cast<const uint8_t*>(data)};
    };
    for (const std::string prefix : {"ffn.ffn.", "shared_experts."}) {
        matrix(prefix + "w1.weight", 2, 2, identity);
        matrix(prefix + "w2.weight", 2, 2, identity);
    }
    const Vec x{-2, 32};
    const double shared = std::pow(16 * std::tanh(2.), 2);
    const Vec ff = dense(w, "", x);
    check(ff[0], 0);
    check(ff[1], shared);

    // Score bias displaces expert 0 despite its highest raw logit. Only expert
    // 10 writes the second coordinate, exposing the unbiased mixture ratio.
    uint16_t gate[22] = {one};
    gate[20] = 0xbf80; // -1
    matrix("gate.weight", 11, 2, gate);
    float bias[11] = {-.3f};
    bias[10] = .3f;
    w.tensors["router_biases"] = {{11}, "F32", reinterpret_cast<const uint8_t*>(bias)};
    uint16_t down[64] = {0x3d00}; // 1/32, so RMS epsilon affects the result
    uint16_t up[64] = {one};
    up[33] = one;
    matrix("routed_expert_down_proj.weight", 32, 2, down);
    matrix("routed_expert_up_proj.weight", 2, 32, up);
    uint16_t norm[32] = {one, one};
    w.tensors["routed_expert_norm.weight"] = {{32}, "BF16", reinterpret_cast<const uint8_t*>(norm)};
    std::vector<uint8_t> first(512), second(512), unit(32, 127);
    first[0] = 2; // E2M1 +1
    second[16] = 12; // E2M1 -2
    for (int id = 1; id <= 10; ++id) {
        const std::string p = "experts." + std::to_string(id) + ".";
        w.tensors[p + "w1.weight"] = {{32, 16}, "U8", first.data()};
        w.tensors[p + "w2.weight"] = {{32, 16}, "U8", id == 10 ? second.data() : first.data()};
        for (const auto* key : {"w1.weight_scale", "w2.weight_scale"})
            w.tensors[p + key] = {{32, 1}, "U8", unit.data()};
    }
    const Vec result = moe(w, "", x, {1, 0});
    const double s = 1 / (1 + std::exp(1.));
    const double h = std::pow(16 * std::tanh(1. / 512), 2) * 3.16 / (4.5 + s);
    const double a = 4.5 * h, b = -2 * s * h;
    const double rms_value = std::sqrt((a*a + b*b) / 32 + 1e-5);
    check(result[0], a / rms_value);
    check(result[1], shared + b / rms_value);
}
