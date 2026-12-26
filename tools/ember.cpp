#include "ember/architectures/qwen2/checkpoint.hpp"
#include "ember/architectures/qwen2/generation.hpp"
#include "ember/chat/chatml.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

[[nodiscard]] std::vector<std::byte> read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) throw std::runtime_error("cannot open model file: " + path.string());
    const std::streamoff end = input.tellg();
    if (end <= 0) throw std::runtime_error("model file is empty or its size cannot be read");
    const auto size = static_cast<std::uintmax_t>(end);
    if (size > std::numeric_limits<std::size_t>::max()
        || size > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max())) {
        throw std::runtime_error("model file is too large for this platform");
    }

    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    input.seekg(0, std::ios::beg);
    input.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    if (!input) throw std::runtime_error("failed while reading model file");
    return bytes;
}

template <typename T>
[[nodiscard]] T parse_number(const std::string_view text, const std::string_view flag) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("invalid value for " + std::string(flag));
    }
    return value;
}

struct Settings final {
    std::size_t max_new_tokens = 128;
    ember::sampling::SamplingOptions sampling{};
    std::string system = "You are a helpful assistant.";
};

[[nodiscard]] Settings parse_settings(const std::span<char*> arguments) {
    Settings settings;
    for (std::size_t index = 0; index < arguments.size(); index += 2) {
        const std::string_view flag(arguments[index]);
        if (index + 1 >= arguments.size()) {
            throw std::invalid_argument("missing value for " + std::string(flag));
        }
        const std::string_view value(arguments[index + 1]);
        if (flag == "--max-new-tokens") settings.max_new_tokens = parse_number<std::size_t>(value, flag);
        else if (flag == "--temperature") settings.sampling.temperature = parse_number<float>(value, flag);
        else if (flag == "--top-k") settings.sampling.top_k = parse_number<std::size_t>(value, flag);
        else if (flag == "--top-p") settings.sampling.top_p = parse_number<float>(value, flag);
        else if (flag == "--seed") settings.sampling.seed = parse_number<std::uint64_t>(value, flag);
        else if (flag == "--system") settings.system = value;
        else throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    return settings;
}

void print_usage() {
    std::cerr
        << "Ember - independent local Qwen2 inference runtime\n\n"
        << "Usage:\n"
        << "  ember inspect MODEL.gguf\n"
        << "  ember run MODEL.gguf \"PROMPT\" [options]    raw completion\n"
        << "  ember chat MODEL.gguf [options]            interactive chat\n\n"
        << "Options: --max-new-tokens N  --temperature T  --top-k K  --top-p P\n"
        << "         --seed N  --system TEXT (chat only)\n";
}

void inspect(const std::filesystem::path& path) {
    const auto bytes = read_file(path);
    const auto checkpoint = ember::architectures::qwen2::load_checkpoint(bytes);
    const auto& config = checkpoint.model.config;
    std::cout << "Architecture: Qwen2\n"
              << "Hidden size: " << config.decoder_layer.hidden_size << '\n'
              << "Layers: " << config.layer_count << '\n'
              << "Attention heads: " << config.decoder_layer.attention_heads << '\n'
              << "KV heads: " << config.decoder_layer.key_value_heads << '\n'
              << "Vocabulary: " << checkpoint.tokenizer.vocabulary_size() << '\n'
              << "RoPE theta: " << config.decoder_layer.rope_theta << '\n'
              << "RMSNorm epsilon: " << config.decoder_layer.rms_norm_epsilon << '\n';
}

/// Generate from prompt_ids, printing text as it arrives. Returns the reply.
[[nodiscard]] std::string stream_reply(
    const ember::architectures::qwen2::LoadedCheckpoint& checkpoint,
    const std::vector<std::uint32_t>& prompt_ids,
    const Settings& settings) {
    std::vector<std::uint32_t> ids;
    std::size_t printed = 0;
    std::string reply;
    (void)ember::architectures::qwen2::generate(
        prompt_ids, checkpoint.model.config, checkpoint.model.weights,
        settings.max_new_tokens, checkpoint.tokenizer.eos_token_id(), settings.sampling,
        [&](const std::uint32_t id) {
            ids.push_back(id);
            reply = checkpoint.tokenizer.decode(ids, true);
            const std::size_t ready = ember::chat::complete_utf8_prefix(reply);
            if (ready > printed) {
                std::cout << std::string_view(reply).substr(printed, ready - printed) << std::flush;
                printed = ready;
            }
            return true;
        });
    std::cout << std::string_view(reply).substr(printed) << '\n';
    return reply;
}

void run(const std::filesystem::path& path, const std::string_view prompt, const Settings& settings) {
    const auto checkpoint = ember::architectures::qwen2::load_checkpoint(read_file(path));
    const auto ids = checkpoint.tokenizer.encode(prompt, {checkpoint.tokenizer.adds_bos(), false});
    (void)stream_reply(checkpoint, ids, settings);
}

void chat(const std::filesystem::path& path, const Settings& settings) {
    const auto checkpoint = ember::architectures::qwen2::load_checkpoint(read_file(path));
    std::vector<ember::chat::Message> history{{"system", settings.system}};
    std::cerr << "Type a message, or /exit to quit.\n";
    std::string line;
    while (std::cerr << "> " && std::getline(std::cin, line)) {
        if (line == "/exit") break;
        if (line.empty()) continue;
        history.push_back({"user", line});
        const auto ids = checkpoint.tokenizer.encode(
            ember::chat::format_chatml(history), {checkpoint.tokenizer.adds_bos(), false});
        history.push_back(
            {"assistant", ember::chat::sanitize_utf8(stream_reply(checkpoint, ids, settings))});
    }
}

}  // namespace

int main(const int argc, char** argv) {
    try {
        if (argc < 3) {
            print_usage();
            return 2;
        }
        const std::string_view command(argv[1]);
        const std::span<char*> arguments(argv, static_cast<std::size_t>(argc));
        if (command == "inspect" && argc == 3) {
            inspect(argv[2]);
            return 0;
        }
        if (command == "run" && argc >= 4) {
            run(argv[2], argv[3], parse_settings(arguments.subspan(4)));
            return 0;
        }
        if (command == "chat") {
            chat(argv[2], parse_settings(arguments.subspan(3)));
            return 0;
        }
        print_usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "ember: " << error.what() << '\n';
        return 1;
    }
}
