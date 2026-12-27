#pragma once

#include "ember/architectures/qwen2/checkpoint.hpp"
#include "ember/sampling/sampler.hpp"

#include <functional>
#include <string>
#include <string_view>
#include <vector>

namespace ember::runtime {

struct Request final {
    std::size_t max_new_tokens{512};
    sampling::SamplingOptions sampling{};
    std::vector<std::string> stop;  // stop strings are witheld across token boundaries
};

struct Reply final {
    std::string text;  // always valid UTF-8
    std::size_t prompt_tokens{0};
    std::size_t reused_tokens{0};
    std::size_t completion_tokens{0};
    bool truncated{false};  // stopped by a length limit, not by the model
};

/// Receives each new piece of text. Return false to cancel.
using TextCallback = std::function<bool(std::string_view)>;

/// One conversation's KV cache. Tokens shared with the previous prompt are not
/// recomputed. Not thread-safe.
class Session final {
public:
    Session(const architectures::qwen2::LoadedCheckpoint& checkpoint, std::size_t context_size);
    [[nodiscard]] std::size_t context_size() const noexcept { return context_size_; }
    [[nodiscard]] Reply generate(const std::vector<std::uint32_t>& prompt,
        const Request& request, const TextCallback& on_text = {});

private:
    void rewind(std::size_t length);

    const architectures::qwen2::LoadedCheckpoint& checkpoint_;
    std::size_t context_size_;
    architectures::qwen2::KvCache cache_;
    std::vector<std::uint32_t> tokens_;  // exactly the tokens held in cache_
};

}  // namespace ember::runtime
