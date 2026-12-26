#pragma once

#include "ember/architectures/qwen2/model.hpp"
#include "ember/formats/gguf.hpp"

#include <cstddef>
#include <span>

namespace ember::architectures::qwen2 {

/// A fully materialized Qwen2 model loaded from a GGUF v3 byte buffer.
/// All tensors are converted to Ember-owned row-major F32 storage.
struct LoadedGgufModel final {
    ModelConfig config;
    ModelWeights weights;
};

/// Parse and load a Qwen2 GGUF checkpoint. GGUF's fastest-first dimensions
/// are reversed into Ember's [rows, columns] matrix convention. Unsupported
/// tensor types, missing required tensors, incompatible metadata, and shape
/// mismatches are reported as exceptions; partial models are never returned.
[[nodiscard]] LoadedGgufModel load_gguf_model(std::span<const std::byte> bytes);

/// Load from an already parsed GGUF descriptor set, allowing tokenizer and
/// model weights to share one bounds-checked parse.
[[nodiscard]] LoadedGgufModel load_gguf_model(
    const formats::GgufFile& file, std::span<const std::byte> bytes);

}  // namespace ember::architectures::qwen2
