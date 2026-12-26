#include "ember/architectures/qwen2/checkpoint.hpp"
#include "ember/architectures/qwen2/generation.hpp"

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

[[nodiscard]] std::size_t parse_count(const std::string_view text) {
    std::size_t value = 0;
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("max-new-tokens must be a non-negative integer");
    }
    return value;
}

void print_usage() {
    std::cerr
        << "Ember - independent local Qwen2 inference runtime\n\n"
        << "Usage:\n"
        << "  ember inspect MODEL.gguf\n"
        << "  ember run MODEL.gguf \"PROMPT\" [--max-new-tokens N]\n";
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

void run(
    const std::filesystem::path& path,
    const std::string_view prompt,
    const std::size_t max_new_tokens) {
    const auto bytes = read_file(path);
    const auto checkpoint = ember::architectures::qwen2::load_checkpoint(bytes);
    const std::string output = ember::architectures::qwen2::generate_greedy_text(
        prompt, checkpoint, max_new_tokens, checkpoint.tokenizer.eos_token_id());
    std::cout << output << '\n';
}

}  // namespace

int main(const int argc, char** argv) {
    try {
        if (argc < 3) {
            print_usage();
            return 2;
        }
        const std::string_view command(argv[1]);
        if (command == "inspect") {
            if (argc != 3) {
                print_usage();
                return 2;
            }
            inspect(argv[2]);
            return 0;
        }
        if (command == "run") {
            if (argc < 4 || argc > 6) {
                print_usage();
                return 2;
            }
            std::size_t max_new_tokens = 128;
            if (argc == 6) {
                if (std::string_view(argv[4]) != "--max-new-tokens") {
                    print_usage();
                    return 2;
                }
                max_new_tokens = parse_count(argv[5]);
            } else if (argc == 5) {
                print_usage();
                return 2;
            }
            run(argv[2], argv[3], max_new_tokens);
            return 0;
        }
        print_usage();
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "ember: " << error.what() << '\n';
        return 1;
    }
}
