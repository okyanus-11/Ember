#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <random>
#include <span>

namespace ember::sampling {

struct SamplingOptions final {
    float temperature{0.0F};  // 0 selects greedy decoding
    std::size_t top_k{0};     // 0 disables top-k
    float top_p{1.0F};        // 1 disables nucleus filtering
    std::uint64_t seed{0};
    float repetition_penalty{1.0F};  // 1 disables
};

/// Temperature, top-k and top-p sampling. Deterministic for a given seed.
class Sampler final {
public:
    explicit Sampler(const SamplingOptions& options);
    [[nodiscard]] std::uint32_t sample(
        const Tensor& logits, std::span<const std::uint32_t> history = {});

private:
    SamplingOptions options_;
    std::mt19937_64 random_;
};

}  // namespace ember::sampling
