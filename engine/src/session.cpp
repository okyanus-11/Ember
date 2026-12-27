#include "ember/runtime/session.hpp"

#include "ember/chat/chatml.hpp"

#include <algorithm>
#include <stdexcept>

namespace ember::runtime {

namespace qwen2 = architectures::qwen2;

Session::Session(const qwen2::LoadedCheckpoint& checkpoint, const std::size_t context_size)
    : checkpoint_(checkpoint), context_size_(context_size) {}

void Session::rewind(const std::size_t length) {
    if (length == 0) {
        cache_ = {};
        tokens_.clear();
        return;
    }
    if (length >= tokens_.size()) return;
    const auto shorten = [length](std::optional<Tensor>& tensor) {
        Shape shape = tensor->shape();
        const std::size_t count = tensor->size() / shape[0] * length;
        shape[0] = length;
        const auto values = tensor->values();
        tensor = Tensor(shape, std::vector<float>(values.begin(),
            values.begin() + static_cast<std::ptrdiff_t>(count)));
    };
    for (auto& layer : cache_.layers) {
        shorten(layer.keys);
        shorten(layer.values);
    }
    cache_.next_position = length;
    tokens_.resize(length);
}

Reply Session::generate(const std::vector<std::uint32_t>& prompt,
    const Request& request, const TextCallback& on_text) {
    if (prompt.empty()) throw std::invalid_argument("prompt produced no tokens");
    if (prompt.size() >= context_size_) {
        throw std::length_error("prompt is longer than the context window");
    }
    sampling::Sampler sampler(request.sampling);

    std::size_t shared = 0;
    // The last prompt token is always re-run, because its logits are needed.
    while (shared < tokens_.size() && shared + 1 < prompt.size() && tokens_[shared] == prompt[shared]) {
        ++shared;
    }
    rewind(shared);

    Reply reply;
    reply.prompt_tokens = prompt.size();
    reply.reused_tokens = shared;
    const auto& model = checkpoint_.model;
    const auto feed = [&](const std::uint32_t id, const bool need_logits) {
        Tensor logits = qwen2::forward_token_logits(id, model.config, model.weights, cache_, need_logits);
        tokens_.push_back(id);
        return logits;
    };
    Tensor logits(Shape{0});
    for (std::size_t index = shared; index < prompt.size(); ++index) {
        logits = feed(prompt[index], index + 1 == prompt.size());
    }

    const std::size_t limit = std::min(request.max_new_tokens, context_size_ - prompt.size());
    std::vector<std::uint32_t> history = prompt;
    std::vector<std::uint32_t> generated;
    std::size_t sent = 0;
    const auto emit = [&](const std::string& raw, const std::size_t ready, const bool flush) {
        std::string clean = chat::sanitize_utf8(std::string_view(raw).substr(0, ready));
        if (!flush) {
            // Keep a possible partial stop marker buffered so markers split across
            // tokenizer pieces are never leaked to streaming clients.
            std::size_t safe = clean.size();
            for (const auto& stop : request.stop) {
                if (stop.empty()) continue;
                if (const auto found = clean.find(stop); found != std::string::npos) {
                    safe = std::min(safe, found);
                    continue;
                }
                const std::size_t max_suffix = std::min(clean.size(), stop.size() - 1);
                for (std::size_t length = 1; length <= max_suffix; ++length) {
                    if (clean.compare(clean.size() - length, length, stop, 0, length) == 0) {
                        safe = std::min(safe, clean.size() - length);
                    }
                }
            }
            clean.resize(safe);
        }
        if (clean.size() <= sent) return true;
        const bool keep = !on_text || on_text(std::string_view(clean).substr(sent));
        sent = clean.size();
        return keep;
    };
    std::string raw;
    bool finished = false;
    bool cancelled = false;
    while (generated.size() < limit) {
        const std::uint32_t next = sampler.sample(logits, history);
        if (checkpoint_.tokenizer.eos_token_id() == next) {
            finished = true;
            break;
        }
        generated.push_back(next);
        history.push_back(next);
        raw = checkpoint_.tokenizer.decode(generated, true);
        std::optional<std::size_t> stop_at;
        for (const auto& stop : request.stop) {
            if (stop.empty()) continue;
            const auto found = raw.find(stop);
            if (found != std::string::npos && (!stop_at || found < *stop_at)) stop_at = found;
        }
        if (stop_at) {
            raw.resize(*stop_at);
            finished = true;
            (void)emit(raw, raw.size(), true);
            break;
        }
        if (!emit(raw, chat::complete_utf8_prefix(raw), false)) {
            cancelled = true;
            break;
        }
        if (generated.size() < limit) logits = feed(next, true);
    }
    if (!cancelled && !finished) (void)emit(raw, raw.size(), true);
    reply.text = chat::sanitize_utf8(raw);
    reply.completion_tokens = generated.size();
    reply.truncated = !finished;
    return reply;
}

}  // namespace ember::runtime
