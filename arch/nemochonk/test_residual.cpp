#include "model.h"
#include <cmath>
#include <stdexcept>

namespace {
nemo::Tensor logits(const float (&x)[3]) {
    return {{3}, "F32", reinterpret_cast<const uint8_t*>(x)};
}

void check(const nemo::Vec& actual, float a, float b) {
    if (actual.size() != 2 || !(std::abs(actual[0] - a) < 1e-5f &&
                                std::abs(actual[1] - b) < 1e-5f))
        throw std::runtime_error("unexpected wide residual value");
}
} // namespace

int main() {
    // sigmoid(+/-log(3)) = 3/4 or 1/4. Use asymmetric logits to catch
    // stream swaps, a flipped retention sign, or a normalized read.
    const float l = std::log(3.f);
    const float reader[] = {l, -l, 0};
    const float writer[] = {-l, 0, l};
    const float retention[] = {l, 0, -l};
    nemo::Weights w;
    w.tensors.emplace("port.writer.write_logit", logits(writer));
    w.tensors.emplace("port.writer.discount.retention_logit", logits(retention));

    nemo::WideResidual residual({4.f, -2.f});
    for (const auto& stream : residual.streams) check(stream, 4.f, -2.f);
    const auto shortcut = residual.read(logits(reader));
    residual.write(w, "port.", {2.f, 4.f});
    // Per-stream keep = (.975, .95, .925), gain = (.5, 1, 1.5).
    check(residual.streams[0], 4.9f, .05f);
    check(residual.streams[1], 5.8f, 2.1f);
    check(residual.streams[2], 6.7f, 4.15f);
    check(shortcut, 6.f, -3.f);
    check(residual.read(logits(reader)), 8.475f, 2.6375f);
}
