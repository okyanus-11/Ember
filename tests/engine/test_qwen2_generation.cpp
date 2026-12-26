#include "ember/architectures/qwen2/generation.hpp"
#include "ember/sampling/greedy.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

namespace {

using ember::Tensor;
using ember::Shape;
using ember::architectures::qwen2::DecoderLayerWeights;
using ember::architectures::qwen2::ModelConfig;
using ember::architectures::qwen2::ModelWeights;

ModelWeights tiny_weights() {
    const Tensor identity(Shape{2, 2}, std::vector<float>{1, 0, 0, 1});
    const Tensor zeros(Shape{2, 2}, std::vector<float>{0, 0, 0, 0});
    const Tensor ones(Shape{2}, std::vector<float>{1, 1});
    DecoderLayerWeights layer{
        ones,
        {identity, std::nullopt},
        {identity, std::nullopt},
        {identity, std::nullopt},
        {identity, std::nullopt},
        ones,
        {zeros, zeros, zeros, std::nullopt, std::nullopt, std::nullopt}};
    return ModelWeights{
        Tensor(Shape{3, 2}, std::vector<float>{1, 0, 0, 1, -1, 1}),
        {layer},
        ones,
        std::nullopt};
}

void greedy_sampler_selects_maximum_and_resolves_ties() {
    const Tensor logits(Shape{4}, std::vector<float>{-1.0F, 3.0F, 3.0F, 0.5F});
    if (ember::sampling::greedy_sample(logits) != 1) {
        throw std::runtime_error("greedy sampler did not select the first maximum logit");
    }
    const Tensor batched(Shape{1, 3}, std::vector<float>{0.0F, -2.0F, 1.0F});
    if (ember::sampling::greedy_sample(batched) != 2) {
        throw std::runtime_error("greedy sampler rejected or misread batch-one logits");
    }
}

void greedy_sampler_rejects_invalid_logits() {
    const Tensor empty(Shape{0});
    try {
        (void)ember::sampling::greedy_sample(empty);
        throw std::runtime_error("greedy sampler accepted empty logits");
    } catch (const std::invalid_argument&) {}
    const Tensor nan_logits(Shape{2}, std::vector<float>{0.0F, std::numeric_limits<float>::quiet_NaN()});
    try {
        (void)ember::sampling::greedy_sample(nan_logits);
        throw std::runtime_error("greedy sampler accepted NaN logits");
    } catch (const std::domain_error&) {}
}

void greedy_generation_produces_bounded_token_ids() {
    const auto weights = tiny_weights();
    const ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const std::array<std::uint32_t, 2> prompt{0, 1};
    const auto generated = ember::architectures::qwen2::generate_greedy(
        prompt, config, weights, 4);
    if (generated.size() != 4) {
        throw std::runtime_error("greedy generation did not produce the requested token count");
    }
    for (const auto token : generated) {
        if (token >= 3) throw std::runtime_error("greedy generation produced an out-of-vocabulary token");
    }
}

void greedy_generation_stops_before_appending_eos() {
    const auto weights = tiny_weights();
    const ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const std::array<std::uint32_t, 1> prompt{1};
    ember::architectures::qwen2::KvCache cache;
    const Tensor logits = ember::architectures::qwen2::forward_token_logits(
        prompt[0], config, weights, cache);
    const auto eos = ember::sampling::greedy_sample(logits);
    const auto generated = ember::architectures::qwen2::generate_greedy(
        prompt, config, weights, 4, eos);
    if (!generated.empty()) {
        throw std::runtime_error("greedy generation appended the configured EOS token");
    }
}

void greedy_generation_rejects_empty_prompt() {
    const auto weights = tiny_weights();
    const ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const std::array<std::uint32_t, 0> prompt{};
    try {
        (void)ember::architectures::qwen2::generate_greedy(prompt, config, weights, 1);
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("greedy generation accepted an empty prompt");
}

}  // namespace

int main() {
    try {
        greedy_sampler_selects_maximum_and_resolves_ties();
        greedy_sampler_rejects_invalid_logits();
        greedy_generation_produces_bounded_token_ids();
        greedy_generation_stops_before_appending_eos();
        greedy_generation_rejects_empty_prompt();
        std::cout << "5/5 generation tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] generation: " << error.what() << '\n';
        return 1;
    }
}
