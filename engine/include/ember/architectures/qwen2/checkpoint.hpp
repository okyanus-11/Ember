#pragma once

#include "ember/architectures/qwen2/gguf_loader.hpp"
#include "ember/tokenizer/qwen2_bpe.hpp"

#include <span>

namespace ember::architectures::qwen2 {

/// A Qwen2 model and its matching tokenizer loaded from one GGUF file.
struct LoadedCheckpoint final {
    LoadedGgufModel model;
    tokenizer::Qwen2BpeTokenizer tokenizer;
};

/// Parse the GGUF once, then construct both the model weights and tokenizer
/// from the same validated metadata/tensor descriptor set.
[[nodiscard]] LoadedCheckpoint load_checkpoint(std::span<const std::byte> bytes);

}  // namespace ember::architectures::qwen2
