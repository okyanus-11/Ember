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
[[nodiscard]] std::optional<T> metadata_number_optional(
    const formats::GgufFile& file, const std::string& key) {
    const auto found = file.metadata.find(key);
    if (found == file.metadata.end()) {
        return std::nullopt;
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

template <typename T>
[[nodiscard]] T metadata_number(const formats::GgufFile& file, const std::string& key) {
    const auto result = metadata_number_optional<T>(file, key);
    if (!result) {
        throw formats::GgufError("missing required Qwen2 GGUF metadata: " + key);
    }
    return *result;
}

[[nodiscard]] const formats::GgufTensorInfo& require_tensor(
    const formats::GgufFile& file, const std::string& name) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&name](const formats::GgufTensorInfo& info) { return info.name == name; });
    if (found == file.tensors.end()) {
        throw formats::GgufError("missing required Qwen2 tensor: " + name);
    }
    switch (found->type) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9:
    case 10: case 11: case 12: case 13: case 14: case 15: case 20: case 23:
    case 24: case 25: case 26: case 27: case 28: case 30: case 34: case 35:
    case 39: case 40: case 41: case 42: case 43: case 143:
        break;
    default:
        throw formats::GgufError("unsupported GGUF tensor type for Qwen2 tensor: " + name);
    }
    return *found;
}

void validate_matrix_descriptor(
    const formats::GgufFile& file, const std::string& name,
    const std::size_t rows, const std::size_t columns) {
    const auto& info = require_tensor(file, name);
    if (info.dimensions.size() != 2
        || info.dimensions[0] != columns || info.dimensions[1] != rows) {
        throw formats::GgufError("Qwen2 tensor has incompatible GGUF dimensions: " + name);
    }
}

void validate_vector_descriptor(
    const formats::GgufFile& file, const std::string& name, const std::size_t length) {
    const auto& info = require_tensor(file, name);
    if (info.dimensions.size() != 1 || info.dimensions[0] != length) {
        throw formats::GgufError("Qwen2 tensor has incompatible GGUF dimensions: " + name);
    }
}

void validate_optional_vector_descriptor(
    const formats::GgufFile& file, const std::string& name, const std::size_t length) {
    const auto found = std::find_if(file.tensors.begin(), file.tensors.end(),
        [&name](const formats::GgufTensorInfo& info) { return info.name == name; });
    if (found != file.tensors.end()) validate_vector_descriptor(file, name, length);
}

[[nodiscard]] Tensor load_matrix(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& name,
    const std::size_t rows,
    const std::size_t columns) {
    validate_matrix_descriptor(file, name, rows, columns);
    Tensor decoded = file.load_f32_tensor(bytes, name);
    return Tensor(Shape{rows, columns},
        std::vector<float>(decoded.values().begin(), decoded.values().end()));
}

[[nodiscard]] Tensor load_vector(
    const formats::GgufFile& file,
    const std::span<const std::byte> bytes,
    const std::string& name,
    const std::size_t length) {
    validate_vector_descriptor(file, name, length);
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
    return ProjectionWeights{
        load_matrix(file, bytes, prefix + ".weight", output_size, input_size),
        load_optional_vector(file, bytes, prefix + ".bias", output_size)};
}

}  // namespace

LoadedGgufModel load_gguf_model(const std::span<const std::byte> bytes) {
    const formats::GgufFile file = formats::GgufParser::parse(bytes);
    return load_gguf_model(file, bytes);
}

LoadedGgufModel load_gguf_model(
    const formats::GgufFile& file, const std::span<const std::byte> bytes) {
    if (bytes.size() != file.file_size) {
        throw formats::GgufError("Qwen2 loader source size differs from parsed GGUF file size");
    }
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
    // Optional in GGUF: when absent, the head dimension is the derived
    // hidden_size / attention_heads quotient. When present it may differ
    // from that quotient, and the projection shapes follow it.
    const std::optional<std::size_t> configured_head_dimension =
        metadata_number_optional<std::size_t>(file, "qwen2.attention.head_dim");

    if (hidden_size == 0 || layer_count == 0 || intermediate_size == 0
        || attention_heads == 0 || key_value_heads == 0
        || (!configured_head_dimension.has_value()
            && hidden_size % attention_heads != 0)
        || attention_heads % key_value_heads != 0
        || !std::isfinite(norm_epsilon) || norm_epsilon <= 0.0F
        || !std::isfinite(rope_theta) || rope_theta <= 0.0) {
        throw formats::GgufError("Qwen2 architecture metadata is internally inconsistent");
    }
    const std::size_t head_dimension = configured_head_dimension.value_or(
        hidden_size / attention_heads);
    if (head_dimension == 0 || head_dimension % 2 != 0) {
        throw formats::GgufError("Qwen2 head dimension must be positive and even");
    }
    if (attention_heads > std::numeric_limits<std::size_t>::max() / head_dimension) {
        throw formats::GgufError("Qwen2 query projection size overflows size_t");
    }
    const std::size_t query_size = attention_heads * head_dimension;
    if (key_value_heads > std::numeric_limits<std::size_t>::max() / head_dimension) {
        throw formats::GgufError("Qwen2 key/value projection size overflows size_t");
    }
    const std::size_t kv_size = key_value_heads * head_dimension;

    const auto embedding = std::find_if(file.tensors.begin(), file.tensors.end(),
        [](const formats::GgufTensorInfo& info) { return info.name == "token_embd.weight"; });
    if (embedding == file.tensors.end() || embedding->dimensions.size() != 2
        || embedding->dimensions[0] != hidden_size || embedding->dimensions[1] == 0) {
        throw formats::GgufError("Qwen2 token_embd.weight dimensions do not match architecture metadata");
    }
    const std::size_t vocabulary_size = embedding->dimensions[1];

    // Validate every required name, type, rank, and dimension before decoding
    // or allocating any of the potentially large model weight tensors.
    validate_matrix_descriptor(file, "token_embd.weight", vocabulary_size, hidden_size);
    validate_vector_descriptor(file, "output_norm.weight", hidden_size);
    const auto output_descriptor = std::find_if(file.tensors.begin(), file.tensors.end(),
        [](const formats::GgufTensorInfo& info) { return info.name == "output.weight"; });
    if (output_descriptor != file.tensors.end()) {
        validate_matrix_descriptor(file, "output.weight", vocabulary_size, hidden_size);
    }
    for (std::size_t index = 0; index < layer_count; ++index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        validate_vector_descriptor(file, prefix + "attn_norm.weight", hidden_size);
        validate_matrix_descriptor(file, prefix + "attn_q.weight", query_size, hidden_size);
        validate_matrix_descriptor(file, prefix + "attn_k.weight", kv_size, hidden_size);
        validate_matrix_descriptor(file, prefix + "attn_v.weight", kv_size, hidden_size);
        validate_matrix_descriptor(file, prefix + "attn_output.weight", hidden_size, query_size);
        validate_vector_descriptor(file, prefix + "ffn_norm.weight", hidden_size);
        validate_matrix_descriptor(file, prefix + "ffn_gate.weight", intermediate_size, hidden_size);
        validate_matrix_descriptor(file, prefix + "ffn_up.weight", intermediate_size, hidden_size);
        validate_matrix_descriptor(file, prefix + "ffn_down.weight", hidden_size, intermediate_size);
        validate_optional_vector_descriptor(file, prefix + "attn_q.bias", query_size);
        validate_optional_vector_descriptor(file, prefix + "attn_k.bias", kv_size);
        validate_optional_vector_descriptor(file, prefix + "attn_v.bias", kv_size);
        validate_optional_vector_descriptor(file, prefix + "attn_output.bias", hidden_size);
        validate_optional_vector_descriptor(file, prefix + "ffn_gate.bias", intermediate_size);
        validate_optional_vector_descriptor(file, prefix + "ffn_up.bias", intermediate_size);
        validate_optional_vector_descriptor(file, prefix + "ffn_down.bias", hidden_size);
    }

    const ModelConfig config{
        DecoderLayerConfig{hidden_size, attention_heads, key_value_heads, rope_theta,
            norm_epsilon, head_dimension},
        layer_count};
    Tensor token_embeddings = load_matrix(
        file, bytes, "token_embd.weight", vocabulary_size, hidden_size);
    std::vector<DecoderLayerWeights> decoder_layers;
    decoder_layers.reserve(layer_count);

    for (std::size_t index = 0; index < layer_count; ++index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        DecoderLayerWeights layer{
            load_vector(file, bytes, prefix + "attn_norm.weight", hidden_size),
            load_projection(file, bytes, prefix + "attn_q", query_size, hidden_size),
            load_projection(file, bytes, prefix + "attn_k", kv_size, hidden_size),
            load_projection(file, bytes, prefix + "attn_v", kv_size, hidden_size),
            load_projection(file, bytes, prefix + "attn_output", hidden_size, query_size),
            load_vector(file, bytes, prefix + "ffn_norm.weight", hidden_size),
            MlpWeights{
                load_matrix(file, bytes, prefix + "ffn_gate.weight", intermediate_size, hidden_size),
                load_matrix(file, bytes, prefix + "ffn_up.weight", intermediate_size, hidden_size),
                load_matrix(file, bytes, prefix + "ffn_down.weight", hidden_size, intermediate_size),
                load_optional_vector(file, bytes, prefix + "ffn_gate.bias", intermediate_size),
                load_optional_vector(file, bytes, prefix + "ffn_up.bias", intermediate_size),
                load_optional_vector(file, bytes, prefix + "ffn_down.bias", hidden_size)}};
        validate_decoder_layer(config.decoder_layer, layer);
        decoder_layers.push_back(std::move(layer));
    }

    Tensor final_norm_weight = load_vector(file, bytes, "output_norm.weight", hidden_size);
    std::optional<Tensor> lm_head_weight;
    const auto output = std::find_if(file.tensors.begin(), file.tensors.end(),
        [](const formats::GgufTensorInfo& info) { return info.name == "output.weight"; });
    if (output != file.tensors.end()) {
        lm_head_weight = load_matrix(file, bytes, "output.weight", vocabulary_size, hidden_size);
    }

    ModelWeights weights{
        std::move(token_embeddings), std::move(decoder_layers),
        std::move(final_norm_weight), std::move(lm_head_weight)};
    return LoadedGgufModel{config, std::move(weights)};
}

}  // namespace ember::architectures::qwen2
