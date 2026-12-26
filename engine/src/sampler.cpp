#include "ember/sampling/sampler.hpp"

#include "ember/sampling/greedy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace ember::sampling {

Sampler::Sampler(const SamplingOptions& options) : options_(options), random_(options.seed) {
    if (!std::isfinite(options.temperature) || options.temperature < 0.0F) {
        throw std::invalid_argument("temperature must be finite and non-negative");
    }
    if (!(options.top_p > 0.0F && options.top_p <= 1.0F)) {
        throw std::invalid_argument("top-p must be in (0, 1]");
    }
}

std::uint32_t Sampler::sample(const Tensor& logits) {
    const std::uint32_t best = greedy_sample(logits);  // also validates logits
    if (options_.temperature == 0.0F) return best;

    std::vector<std::uint32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0U);
    std::stable_sort(ids.begin(), ids.end(), [&logits](const std::uint32_t a, const std::uint32_t b) {
        return logits.at(a) > logits.at(b);
    });
    if (options_.top_k != 0 && options_.top_k < ids.size()) ids.resize(options_.top_k);

    // Subtracting the maximum keeps exp() from overflowing.
    std::vector<double> weights;
    weights.reserve(ids.size());
    for (const auto id : ids) {
        weights.push_back(std::exp(
            (static_cast<double>(logits.at(id)) - logits.at(best)) / options_.temperature));
    }
    const double total = std::accumulate(weights.begin(), weights.end(), 0.0);
    double kept = 0.0;
    std::size_t count = 0;
    while (count < weights.size()) {
        kept += weights[count++];
        if (kept >= options_.top_p * total) break;
    }

    const double unit = static_cast<double>(random_() >> 11U) * 0x1.0p-53;
    double remaining = unit * kept;
    for (std::size_t index = 0; index < count; ++index) {
        remaining -= weights[index];
        if (remaining < 0.0) return ids[index];
    }
    return ids[count - 1];
}

}  // namespace ember::sampling
