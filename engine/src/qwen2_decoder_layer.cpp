#include "ember/architectures/qwen2/decoder_layer.hpp"

#include "ember/ops/attention.hpp"
#include "ember/ops/elementwise.hpp"
#include "ember/ops/linear.hpp"
#include "ember/ops/normalization.hpp"
#include "ember/ops/rope.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ember::architectures::qwen2 {
namespace {

/// Effective per-head dimension: the configured value, or the derived
/// hidden_size / attention_heads quotient when none is configured.
/// Callers validate the configuration first, so this never divides by zero
/// or returns a bogus value on the paths that use the result for shapes.
[[nodiscard]] std::size_t effective_head_dimension(const DecoderLayerConfig& config) {
    if (config.head_dimension != 0) return config.head_dimension;
    if (config.attention_heads == 0) return 0;
    return config.hidden_size / config.attention_heads;
}

void validate_projection(
    const ProjectionWeights& projection,
    const std::size_t input_features,
    const std::size_t output_features,
    const char* name) {
    if (projection.weight.rank() != 2
        || projection.weight.shape()[0] != output_features
        || projection.weight.shape()[1] != input_features) {
        throw std::invalid_argument(std::string("Qwen2 ") + name + " projection weight shape is invalid");
    }
    if (projection.bias.has_value()
        && (projection.bias->rank() != 1 || projection.bias->size() != output_features)) {
        throw std::invalid_argument(std::string("Qwen2 ") + name + " projection bias shape is invalid");
    }
}

void validate_norm_weight(const Tensor& weight, const std::size_t hidden_size, const char* name) {
    if (weight.rank() != 1 || weight.size() != hidden_size) {
        throw std::invalid_argument(std::string("Qwen2 ") + name + " RMSNorm weight shape is invalid");
    }
}

void validate_mlp_weights(const MlpWeights& weights, const std::size_t hidden_size) {
    if (weights.gate_projection.rank() != 2 || weights.up_projection.rank() != 2
        || weights.down_projection.rank() != 2) {
        throw std::invalid_argument("Qwen2 MLP projection weights must be rank-2 matrices");
    }
    if (weights.gate_projection.shape() != weights.up_projection.shape()
        || weights.gate_projection.shape()[1] != hidden_size) {
        throw std::invalid_argument("Qwen2 MLP gate/up weight shapes are invalid");
    }
    const std::size_t intermediate_size = weights.gate_projection.shape()[0];
    if (intermediate_size == 0 || weights.down_projection.shape()[0] != hidden_size
        || weights.down_projection.shape()[1] != intermediate_size) {
        throw std::invalid_argument("Qwen2 MLP down projection weight shape is invalid");
    }
    if (weights.gate_bias.has_value()
        && (weights.gate_bias->rank() != 1 || weights.gate_bias->size() != intermediate_size)) {
        throw std::invalid_argument("Qwen2 MLP gate bias shape is invalid");
    }
    if (weights.up_bias.has_value()
        && (weights.up_bias->rank() != 1 || weights.up_bias->size() != intermediate_size)) {
        throw std::invalid_argument("Qwen2 MLP up bias shape is invalid");
    }
    if (weights.down_bias.has_value()
        && (weights.down_bias->rank() != 1 || weights.down_bias->size() != hidden_size)) {
        throw std::invalid_argument("Qwen2 MLP down bias shape is invalid");
    }
}

[[nodiscard]] Tensor project(
    const Tensor& input,
    const ProjectionWeights& projection) {
    return projection.bias.has_value()
        ? ops::linear(input, projection.weight, *projection.bias)
        : ops::linear(input, projection.weight);
}

[[nodiscard]] Tensor split_heads(
    const Tensor& projected,
    const std::size_t head_count,
    const std::size_t head_dimension) {
    const auto values = projected.values();
    return Tensor(
        Shape{projected.shape()[0], head_count, head_dimension},
        std::vector<float>(values.begin(), values.end()));
}

[[nodiscard]] Tensor flatten_heads(const Tensor& headed) {
    const auto values = headed.values();
    return Tensor(
        Shape{headed.shape()[0], headed.shape()[1] * headed.shape()[2]},
        std::vector<float>(values.begin(), values.end()));
}

[[nodiscard]] Tensor append_cache(
    const std::optional<Tensor>& cached,
    const Tensor& current,
    const std::size_t position,
    const std::size_t heads,
    const std::size_t head_dimension,
    const char* label) {
    if (current.rank() != 3 || current.shape() != Shape{1, heads, head_dimension}) {
        throw std::invalid_argument(std::string("Qwen2 current ") + label + " shape is invalid");
    }
    if (!cached.has_value()) {
        if (position != 0) {
            throw std::invalid_argument("Qwen2 KV cache is empty at a nonzero position");
        }
        return current;
    }
    if (cached->rank() != 3 || cached->shape()[0] != position
        || cached->shape()[1] != heads || cached->shape()[2] != head_dimension) {
        throw std::invalid_argument(std::string("Qwen2 cached ") + label + " shape or position is inconsistent");
    }
    if (position == std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("Qwen2 KV cache sequence length overflows size_t");
    }
    Tensor result(Shape{position + 1, heads, head_dimension});
    std::copy(cached->values().begin(), cached->values().end(), result.values().begin());
    std::copy(current.values().begin(), current.values().end(),
        result.values().begin() + static_cast<std::ptrdiff_t>(cached->size()));
    return result;
}

}  // namespace

void validate_decoder_layer(
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights) {
        if (config.attention_heads == 0 || config.key_value_heads == 0
            || config.attention_heads % config.key_value_heads != 0) {
            throw std::invalid_argument("Qwen2 decoder attention head counts are incompatible");
        }
        const std::size_t head_dimension = effective_head_dimension(config);
        if (head_dimension == 0 || head_dimension % 2 != 0) {
            throw std::invalid_argument("Qwen2 decoder head dimension must be nonzero and even");
        }
        if (config.attention_heads > std::numeric_limits<std::size_t>::max() / head_dimension) {
            throw std::invalid_argument("Qwen2 decoder query projection size overflows size_t");
        }
        const std::size_t query_features = config.attention_heads * head_dimension;
        if (!std::isfinite(config.rope_theta) || config.rope_theta <= 0.0
            || !std::isfinite(config.rms_norm_epsilon) || config.rms_norm_epsilon <= 0.0F) {
            throw std::invalid_argument("Qwen2 decoder RoPE theta and RMSNorm epsilon must be finite and positive");
        }
    
        validate_norm_weight(weights.input_layer_norm_weight, config.hidden_size, "input");
        validate_norm_weight(weights.post_attention_layer_norm_weight, config.hidden_size, "post-attention");
        const std::size_t kv_features = config.key_value_heads * head_dimension;
        validate_projection(weights.query_projection, config.hidden_size, query_features, "query");
        validate_projection(weights.key_projection, config.hidden_size, kv_features, "key");
        validate_projection(weights.value_projection, config.hidden_size, kv_features, "value");
        validate_projection(weights.output_projection, query_features, config.hidden_size, "output");
        validate_mlp_weights(weights.mlp, config.hidden_size);
}

Tensor decoder_layer(
    const Tensor& hidden_states,
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights) {
    if (hidden_states.rank() != 2) {
        throw std::invalid_argument("Qwen2 decoder input must be a rank-2 sequence tensor");
    }
    if (config.hidden_size == 0 || hidden_states.shape()[1] != config.hidden_size) {
        throw std::invalid_argument("Qwen2 decoder input hidden size does not match its configuration");
    }
    validate_decoder_layer(config, weights);
    const std::size_t head_dimension = effective_head_dimension(config);

    const Tensor normalized = ops::rms_norm_last_dim(
        hidden_states, weights.input_layer_norm_weight, config.rms_norm_epsilon);
    const Tensor query_projection = project(normalized, weights.query_projection);
    const Tensor key_projection = project(normalized, weights.key_projection);
    const Tensor value_projection = project(normalized, weights.value_projection);

    Tensor queries = split_heads(query_projection, config.attention_heads, head_dimension);
    Tensor keys = split_heads(key_projection, config.key_value_heads, head_dimension);
    const Tensor values = split_heads(value_projection, config.key_value_heads, head_dimension);
    queries = ops::apply_rope(queries, config.rope_theta);
    keys = ops::apply_rope(keys, config.rope_theta);

    const Tensor attention = ops::causal_attention(queries, keys, values);
    const Tensor attention_flat = flatten_heads(attention);
    const Tensor projected_attention = project(attention_flat, weights.output_projection);
    const Tensor after_attention = ops::add(hidden_states, projected_attention);

    const Tensor post_attention_norm = ops::rms_norm_last_dim(
        after_attention, weights.post_attention_layer_norm_weight, config.rms_norm_epsilon);
    const Tensor mlp_output = mlp(post_attention_norm, weights.mlp);
    return ops::add(after_attention, mlp_output);
}


std::pair<Tensor, LayerKvCache> decoder_layer_step(
    const Tensor& hidden_state,
    const DecoderLayerConfig& config,
    const DecoderLayerWeights& weights,
    const LayerKvCache& cache,
    const std::size_t position) {
    if (hidden_state.rank() != 2 || hidden_state.shape()[0] != 1
        || hidden_state.shape()[1] != config.hidden_size) {
        throw std::invalid_argument("Qwen2 incremental decoder input must have shape [1, hidden_size]");
    }
    if (cache.keys.has_value() != cache.values.has_value()) {
        throw std::invalid_argument("Qwen2 KV cache must contain both keys and values");
    }
    validate_decoder_layer(config, weights);
    const std::size_t head_dimension = effective_head_dimension(config);

    const Tensor normalized = ops::rms_norm_last_dim(
        hidden_state, weights.input_layer_norm_weight, config.rms_norm_epsilon);
    const Tensor query_projection = project(normalized, weights.query_projection);
    const Tensor key_projection = project(normalized, weights.key_projection);
    const Tensor value_projection = project(normalized, weights.value_projection);

    Tensor queries = split_heads(query_projection, config.attention_heads, head_dimension);
    Tensor keys = split_heads(key_projection, config.key_value_heads, head_dimension);
    const Tensor values = split_heads(value_projection, config.key_value_heads, head_dimension);
    queries = ops::apply_rope(queries, config.rope_theta, position);
    keys = ops::apply_rope(keys, config.rope_theta, position);

    LayerKvCache next_cache;
    next_cache.keys = append_cache(
        cache.keys, keys, position, config.key_value_heads, head_dimension, "keys");
    next_cache.values = append_cache(
        cache.values, values, position, config.key_value_heads, head_dimension, "values");

    const Tensor attention = ops::causal_attention(
        queries, *next_cache.keys, *next_cache.values, position);
    const Tensor attention_flat = flatten_heads(attention);
    const Tensor projected_attention = project(attention_flat, weights.output_projection);
    const Tensor after_attention = ops::add(hidden_state, projected_attention);
    const Tensor post_attention_norm = ops::rms_norm_last_dim(
        after_attention, weights.post_attention_layer_norm_weight, config.rms_norm_epsilon);
    const Tensor mlp_output = mlp(post_attention_norm, weights.mlp);
    Tensor output = ops::add(after_attention, mlp_output);
    return {std::move(output), std::move(next_cache)};
}

}  // namespace ember::architectures::qwen2
