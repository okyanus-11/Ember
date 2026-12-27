#include "models.hpp"
#include "server.hpp"

#include "ember/chat/chatml.hpp"
#include "ember/runtime/session.hpp"

#include <charconv>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>

namespace {

namespace qwen2 = ember::architectures::qwen2;

[[nodiscard]] qwen2::LoadedCheckpoint load(const std::string& name) {
    const auto path = ember::models::resolve(name);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input ? static_cast<std::streamoff>(input.tellg()) : 0;
    if (size <= 0) throw std::runtime_error("cannot read model file: " + path.string());
    std::vector<std::byte> bytes(static_cast<std::size_t>(size));
    input.seekg(0);
    input.read(reinterpret_cast<char*>(bytes.data()), size);
    if (!input) throw std::runtime_error("failed while reading model file");
    std::cerr << "Loading " << path.filename().string() << "...\n";
    return qwen2::load_checkpoint(bytes);
}

template <typename T>
[[nodiscard]] T parse(const std::string_view text, const std::string_view flag) {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size()) {
        throw std::invalid_argument("invalid value for " + std::string(flag));
    }
    return value;
}

struct Settings {
    ember::runtime::Request request{};
    std::optional<std::uint64_t> seed;
    std::string system = "You are a helpful assistant.";
    std::size_t context = 4096;
    std::uint16_t port = 11434;
};

[[nodiscard]] Settings settings_for(const bool conversational, const std::span<char*> arguments) {
    Settings settings;
    auto& sampling = settings.request.sampling;
    if (conversational) {  // the model publisher's suggested chat settings
        sampling.temperature = 0.7F;
        sampling.top_k = 20;
        sampling.top_p = 0.8F;
        sampling.repetition_penalty = 1.05F;
    }
    for (std::size_t index = 0; index < arguments.size(); index += 2) {
        const std::string_view flag(arguments[index]);
        if (index + 1 >= arguments.size()) throw std::invalid_argument("missing value for " + std::string(flag));
        const std::string_view value(arguments[index + 1]);
        if (flag == "--max-new-tokens") settings.request.max_new_tokens = parse<std::size_t>(value, flag);
        else if (flag == "--temperature") sampling.temperature = parse<float>(value, flag);
        else if (flag == "--top-k") sampling.top_k = parse<std::size_t>(value, flag);
        else if (flag == "--top-p") sampling.top_p = parse<float>(value, flag);
        else if (flag == "--repeat-penalty") sampling.repetition_penalty = parse<float>(value, flag);
        else if (flag == "--seed") settings.seed = parse<std::uint64_t>(value, flag);
        else if (flag == "--system") settings.system = value;
        else if (flag == "--context") settings.context = parse<std::size_t>(value, flag);
        else if (flag == "--port") settings.port = parse<std::uint16_t>(value, flag);
        else throw std::invalid_argument("unknown option: " + std::string(flag));
    }
    if (settings.context < 2 || settings.context > 32768) throw std::invalid_argument("--context must be 2-32768");
    sampling.seed = settings.seed.value_or(static_cast<std::uint64_t>(std::time(nullptr)));
    return settings;
}

ember::runtime::Reply stream(ember::runtime::Session& session,
    const std::vector<std::uint32_t>& prompt, const Settings& settings) {
    const auto start = std::chrono::steady_clock::now();
    const auto reply = session.generate(prompt, settings.request, [](const std::string_view text) {
        std::cout << text << std::flush;
        return true;
    });
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::cout << std::endl;
    std::fprintf(stderr, "[%zu tokens in %.1f s, %zu prompt tokens (%zu reused)%s]\n",
        reply.completion_tokens, seconds, reply.prompt_tokens, reply.reused_tokens,
        reply.truncated ? ", stopped at length limit" : "");
    return reply;
}

void chat(const std::string& model, Settings settings) {
    const auto checkpoint = load(model);
    const auto& tokenizer = checkpoint.tokenizer;
    ember::runtime::Session session(checkpoint, settings.context);
    std::vector<ember::chat::Message> history{{"system", settings.system}};
    std::cerr << "Type a message. /new starts over, /exit quits.\n";
    std::string line;
    while (std::cerr << "> " && std::getline(std::cin, line)) {
        if (line == "/exit") break;
        if (line == "/new") { history.resize(1); continue; }
        if (line.empty()) continue;
        history.push_back({"user", ember::chat::sanitize_utf8(line)});
        std::vector<std::uint32_t> prompt;
        for (;;) {
            prompt = tokenizer.encode(ember::chat::format_chatml(history), {tokenizer.adds_bos(), false});
            // Keep a quarter of the window for the reply by forgetting old turns.
            if (prompt.size() < settings.context - settings.context / 4 || history.size() <= 2) break;
            history.erase(history.begin() + 1, history.begin() + 3);
        }
        if (prompt.size() >= settings.context) {
            std::cerr << "That message is too long for the context window.\n";
            history.pop_back();
            continue;
        }
        history.push_back({"assistant", stream(session, prompt, settings).text});
    }
}

void usage() {
    std::cerr << "Ember 1.0 - local Qwen2 inference\n\n"
        "  ember pull qwen2.5-0.5b        download and verify a model\n"
        "  ember list | ember rm NAME     manage downloaded models\n"
        "  ember chat MODEL               chat in the terminal\n"
        "  ember serve MODEL              web UI, Ollama-style and OpenAI APIs (127.0.0.1:11434)\n"
        "  ember run MODEL \"PROMPT\"       raw completion\n"
        "  ember inspect MODEL            show model details\n\n"
        "MODEL is a name or a .gguf path.\n"
        "Options: --max-new-tokens N --temperature T --top-k K --top-p P\n"
        "         --repeat-penalty R --seed N --context N --system TEXT --port N\n";
}

}  // namespace

int main(const int argc, char** argv) {
    try {
        const std::span<char*> arguments(argv, static_cast<std::size_t>(argc));
        const std::string command = argc > 1 ? argv[1] : "";
        if (command == "list" && argc == 2) ember::models::list();
        else if (command == "pull" && argc == 3) ember::models::pull(argv[2]);
        else if (command == "rm" && argc == 3) ember::models::remove(argv[2]);
        else if (command == "inspect" && argc == 3) {
            const auto checkpoint = load(argv[2]);
            const auto& config = checkpoint.model.config;
            std::cout << "Architecture: Qwen2\nHidden size: " << config.decoder_layer.hidden_size
                      << "\nLayers: " << config.layer_count
                      << "\nAttention heads: " << config.decoder_layer.attention_heads
                      << "\nKV heads: " << config.decoder_layer.key_value_heads
                      << "\nVocabulary: " << checkpoint.tokenizer.vocabulary_size() << '\n';
        } else if (command == "run" && argc >= 4) {
            const Settings settings = settings_for(false, arguments.subspan(4));
            const auto checkpoint = load(argv[2]);
            ember::runtime::Session session(checkpoint, settings.context);
            (void)stream(session, checkpoint.tokenizer.encode(
                argv[3], {checkpoint.tokenizer.adds_bos(), false}), settings);
        } else if (command == "chat" && argc >= 3) {
            chat(argv[2], settings_for(true, arguments.subspan(3)));
        } else if (command == "serve" && argc >= 3) {
            const Settings settings = settings_for(true, arguments.subspan(3));
            const auto model_path = ember::models::resolve(argv[2]);
            const auto checkpoint = load(argv[2]);
            const std::filesystem::path requested(argv[2]);
            const std::string model_name = requested.extension() == ".gguf"
                ? requested.stem().string() : argv[2];
            ember::server::serve(checkpoint, model_name, model_path,
                settings.port, settings.context, settings.request);
        } else {
            usage();
            return command == "help" || command == "--help" ? 0 : 2;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ember: " << error.what() << '\n';
        return 1;
    }
}
