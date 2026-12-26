#include "ember/architectures/qwen2/gguf_loader.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>

namespace ember::architectures::qwen2 {
namespace {

template <typename T>
[[nodiscard]] T metadata_number(const formats::GgufFile& file, const std::string& key) {
    const auto found = file.metadata.find(key);
    if (found == file.metadata.end()) {
        throw formats::GgufError("missing required Qwen2 GGUF metadata: " + key);
    }

    long double number = 0;
    const bool valid = std::visit([&number](const auto& value) {
        using V = std::decay_t<decltype(value)>;
        if constexpr (std::is_arithmetic_v<V> && !std::is_same_v<V, bool>) {
            number = static_cast<long double>(value);
            return std::isfinite(number);
        }
        return false;
    }, found->second);
    if (!valid || number < 0
        || number > static_cast<long double>(std::numeric_limits<T>::max())) {
        throw formats::GgufError("invalid numeric Qwen2 GGUF metadata: " + key);
    }
    if constexpr (std::is_integral_v<T>) {
        if (std::floor(number) != number) {
            throw formats::GgufError("Qwen2 GGUF metadata must be an integer: " + key);
        }
    }
    const T result = static_cast<T>(number);
    if constexpr (std::is_floating_point_v<T>) {
        if (!std::isfinite(result)) {
            throw formats::GgufError("Qwen2 GGUF metadata is outside the supported range: " + key);
        }
    }
    return result;
}

[[nodiscard]] std::string tensor_name(const std::size_t layer, const char* suffix) {
    return "blk." + std::to_string(layer) + "." + suffix;
}

[[nodiscard]] Tensor load_matrix(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& name,
    const std::size_t rows,
    const std::size_t columns) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&name](const formats::GgufTensorInfo& info) { return info.name == name; });
    if (found == file.tensors.end()) {
        throw formats::GgufError("missing required Qwen2 tensor: " + name);
    }
    if (found->dimensions.size() != 2
        || found->dimensions[0] != columns
        || found->dimensions[1] != rows) {
        throw formats::GgufError("Qwen2 tensor has incompatible GGUF dimensions: " + name);
    }
    Tensor decoded = file.load_f32_tensor(bytes, name);
    return Tensor(Shape{rows, columns},
        std::vector<float>(decoded.values().begin(), decoded.values().end()));
}

[[nodiscard]] Tensor load_vector(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& name,
    const std::size_t length) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&name](const formats::GgufTensorInfo& info) { return info.name == name; });
    if (found == file.tensors.end()) {
        throw formats::GgufError("missing required Qwen2 tensor: " + name);
    }
    if (found->dimensions.size() != 1 || found->dimensions[0] != length) {
        throw formats::GgufError("Qwen2 tensor has incompatible GGUF dimensions: " + name);
    }
    return file.load_f32_tensor(bytes, name);
}

[[nodiscard]] std::optional<Tensor> load_optional_vector(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& name,
    const std::size_t length) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&name](const formats::GgufTensorInfo& info) { return info.name == name; });
    if (found == file.tensors.end()) return std::nullopt;
    return load_vector(file, bytes, name, length);
}

[[nodiscard]] ProjectionWeights load_projection(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& prefix,
    const std::size_t output_size,
    const std::size_t input_size) {
    ProjectionWeights result;
    result.weight = load_matrix(file, bytes, prefix + ".weight", output_size, input_size);
    result.bias = load_optional_vector(file, bytes, prefix + ".bias", output_size);
    return result;
}

}  // namespace

LoadedGgufModel load_gguf_model(const std::span<const std::byte> bytes) {
    const formats::GgufFile file = formats::GgufParser::parse(bytes);
    const auto architecture = file.metadata.find("general.architecture");
    if (architecture == file.metadata.end()) {
        throw formats::GgufError("GGUF is missing general.architecture");
    }
    const auto* architecture_name = std::get_if<std::string>(&architecture->second);
    if (architecture_name == nullptr || *architecture_name != "qwen2") {
        throw formats::GgufError("only GGUF general.architecture=qwen2 is supported");
    }

    const std::size_t hidden_size =
        metadata_number<std::size_t>(file, "qwen2.embedding_length");
    const std::size_t layer_count =
        metadata_number<std::size_t>(file, "qwen2.block_count");
    const std::size_t intermediate_size =
        metadata_number<std::size_t>(file, "qwen2.feed_forward_length");
    const std::size_t attention_heads =
        metadata_number<std::size_t>(file, "qwen2.attention.head_count");
    const std::size_t key_value_heads =
        metadata_number<std::size_t>(file, "qwen2.attention.head_count_kv");
    const float norm_epsilon =
        metadata_number<float>(file, "qwen2.attention.layer_norm_rms_epsilon");
    const double rope_theta =
        metadata_number<double>(file, "qwen2.rope.freq_base");

    if (hidden_size == 0 || layer_count == 0 || intermediate_size == 0
        || attention_heads == 0 || key_value_heads == 0
        || hidden_size % attention_heads != 0
        || attention_heads % key_value_heads != 0
        || !std::isfinite(norm_epsilon) || norm_epsilon <= 0.0F
        || !std::isfinite(rope_theta) || rope_theta <= 0.0) {
        throw formats::GgufError("Qwen2 architecture metadata is internally inconsistent");
    }
    const std::size_t head_dimension = hidden_size / attention_heads;
    if (head_dimension == 0 || head_dimension % 2 != 0) {
        throw formats::GgufError("Qwen2 head dimension must be positive and even");
    }
    if (key_value_heads > std::numeric_limits<std::size_t>::max() / head_dimension) {
        throw formats::GgufError("Qwen2 key/value projection size overflows size_t");
    }
    const std::size_t kv_size = key_value_heads * head_dimension;

    const auto embedding = std::find_if(file.tensors.begin(), file.tensors.end(),
        [](const formats::GgufTensorInfo& info) { return info.name == "token_embd.weight"; });
    if (embedding == file.tensors.end() || embedding->dimensions.size() != 2
        || embedding->dimensions[0] == 0 || embedding->dimensions[1] != hidden_size) {
        throw formats::GgufError("Qwen2 token_embd.weight dimensions do not match architecture metadata");
    }
    const std::size_t vocabulary_size = embedding->dimensions[0];

    LoadedGgufModel loaded;
    loaded.config.decoder_layer = DecoderLayerConfig{
        hidden_size, attention_heads, key_value_heads, rope_theta, norm_epsilon};
    loaded.config.layer_count = layer_count;
    loaded.weights.token_embeddings = load_matrix(
        file, bytes, "token_embd.weight", vocabulary_size, hidden_size);
    loaded.weights.decoder_layers.reserve(layer_count);

    for (std::size_t index = 0; index < layer_count; ++index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        DecoderLayerWeights layer;
        layer.input_layer_norm_weight = load_vector(
            file, bytes, prefix + "attn_norm.weight", hidden_size);
        layer.query_projection = load_projection(
            file, bytes, prefix + "attn_q", hidden_size, hidden_size);
        layer.key_projection = load_projection(
            file, bytes, prefix + "attn_k", kv_size, hidden_size);
        layer.value_projection = load_projection(
            file, bytes, prefix + "attn_v", kv_size, hidden_size);
        layer.output_projection = load_projection(
            file, bytes, prefix + "attn_output", hidden_size, hidden_size);
        layer.post_attention_layer_norm_weight = load_vector(
            file, bytes, prefix + "ffn_norm.weight", hidden_size);
        layer.mlp.gate_projection = load_matrix(
            file, bytes, prefix + "ffn_gate.weight", intermediate_size, hidden_size);
        layer.mlp.up_projection = load_matrix(
            file, bytes, prefix + "ffn_up.weight", intermediate_size, hidden_size);
        layer.mlp.down_projection = load_matrix(
            file, bytes, prefix + "ffn_down.weight", hidden_size, intermediate_size);
        layer.mlp.gate_bias = load_optional_vector(
            file, bytes, prefix + "ffn_gate.bias", intermediate_size);
        layer.mlp.up_bias = load_optional_vector(
            file, bytes, prefix + "ffn_up.bias", intermediate_size);
        layer.mlp.down_bias = load_optional_vector(
            file, bytes, prefix + "ffn_down.bias", hidden_size);
        validate_decoder_layer(loaded.config.decoder_layer, layer);
        loaded.weights.decoder_layers.push_back(std::move(layer));
    }

    loaded.weights.final_norm_weight = load_vector(
        file, bytes, "output_norm.weight", hidden_size);
    const auto output = std::find_if(file.tensors.begin(), file.tensors.end(),
        [](const formats::GgufTensorInfo& info) { return info.name == "output.weight"; });
    if (output != file.tensors.end()) {
        loaded.weights.lm_head_weight = load_matrix(
            file, bytes, "output.weight", vocabulary_size, hidden_size);
    }

    return loaded;
}

}  // namespace ember::architectures::qwen2
