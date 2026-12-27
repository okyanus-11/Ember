#include "ember/sampling/sampler.hpp"

#include "ember/sampling/greedy.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace ember::sampling {

Sampler::Sampler(const SamplingOptions& options) : options_(options), random_(options.seed) {
    if (!std::isfinite(options.temperature) || options.temperature < 0.0F) {
        throw std::invalid_argument("temperature must be finite and non-negative");
    }
    if (!(options.repetition_penalty > 0.0F)) {
        throw std::invalid_argument("repetition penalty must be positive");
    }
    if (!(options.top_p > 0.0F && options.top_p <= 1.0F)) {
        throw std::invalid_argument("top-p must be in (0, 1]");
    }
}

std::uint32_t Sampler::sample(
    const Tensor& raw, const std::span<const std::uint32_t> history) {
    Tensor logits = raw;
    if (options_.repetition_penalty != 1.0F) {
        const std::unordered_set<std::uint32_t> seen(history.begin(), history.end());
        for (const auto id : seen) {
            if (id >= logits.size()) continue;
            float& value = logits.at(id);
            value = value > 0.0F ? value / options_.repetition_penalty
                                 : value * options_.repetition_penalty;
        }
    }
    const std::uint32_t best = greedy_sample(logits);  // also validates logits
    if (options_.temperature == 0.0F) return best;

    std::vector<std::uint32_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0U);
    const std::size_t limit = options_.top_k == 0 ? ids.size() : std::min(options_.top_k, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(limit), ids.end(),
        [&logits](const std::uint32_t a, const std::uint32_t b) {
            return logits.at(a) > logits.at(b) || (logits.at(a) == logits.at(b) && a < b);
        });
    ids.resize(limit);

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
