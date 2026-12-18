#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nemo {
using Vec = std::vector<float>;
inline float bf16_at(const uint8_t* p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    uint32_t word = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &word, 4);
    return f;
}
struct Tensor {
    std::vector<size_t> shape;
    std::string dtype;
    const uint8_t* data;
    size_t size() const {
        size_t n = 1;
        for (auto dim : shape) n *= dim;
        return n;
    }
    float operator[](size_t i) const {
        if (i >= size()) throw std::out_of_range("tensor index");
        if (dtype == "BF16") return bf16_at(data + 2*i);
        if (dtype == "U8") return data[i];
        if (dtype != "F32") throw std::invalid_argument(dtype);
        float f;
        std::memcpy(&f, data + 4*i, 4);
        return f;
    }
};
struct Weights {
    std::unordered_map<std::string,Tensor> tensors;
    const Tensor& at(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("missing tensor: " + name);
        return it->second;
    }
    bool has(const std::string& name) const { return tensors.count(name) != 0; }
};
inline Vec values(const Weights& w, const std::string& name) {
    const auto& t = w.at(name);
    Vec out(t.size());
    for (size_t i=0; i<out.size(); ++i) out[i] = t[i];
    return out;
}
inline Vec rms(const Weights& w, const std::string& name, const Vec& x, float eps=1e-5f) {
    Vec out = values(w,name);
    if (out.size()!=x.size() || x.empty()) throw std::runtime_error("RMS shape: " + name);
    float ss = 0;
    for (float v : x) ss += v*v;
    float inv = 1.f / std::sqrt(ss/x.size()+eps);
    for (size_t i=0; i<x.size(); ++i) out[i] *= inv*x[i];
    return out;
}
inline Vec linear(const Weights& w, const std::string& name, const Vec& x) {
    const auto& t = w.at(name);
    if (t.shape.size()!=2 || t.shape[1]!=x.size() || t.dtype!="BF16")
        throw std::runtime_error("expected BF16 matrix matching input: " + name);
    Vec out(t.shape[0]);
    const size_t n=x.size();
    #pragma omp parallel for schedule(static) if(out.size()*n >= 1000000)
    for (size_t r=0; r<out.size(); ++r) {
        const auto* row = t.data + 2*r*n;
        float sum=0;
        #pragma omp simd reduction(+:sum)
        for (size_t j=0; j<n; ++j) sum += bf16_at(row + 2*j)*x[j];
        out[r]=sum;
    }
    return out;
}
} // namespace nemo
