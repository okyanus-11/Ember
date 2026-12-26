#include "ember/architectures/qwen2/checkpoint.hpp"

#include <utility>

namespace ember::architectures::qwen2 {

LoadedCheckpoint load_checkpoint(const std::span<const std::byte> bytes) {
    const formats::GgufFile file = formats::GgufParser::parse(bytes);
    LoadedGgufModel model = load_gguf_model(file, bytes);
    tokenizer::Qwen2BpeTokenizer tokenizer = tokenizer::Qwen2BpeTokenizer::from_gguf(file);
    return LoadedCheckpoint{std::move(model), std::move(tokenizer)};
}

}  // namespace ember::architectures::qwen2
