#include "server.hpp"

#include "json.hpp"
#include "web_ui.hpp"

#include "ember/chat/chatml.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

namespace ember::server {
namespace {

constexpr std::size_t kMaxHeader = 16 * 1024;
constexpr std::size_t kMaxBody = 1024 * 1024;

struct State {
    const architectures::qwen2::LoadedCheckpoint& checkpoint;
    std::string model_name;
    std::filesystem::path model_path;
    std::uint16_t port;
    runtime::Request defaults;
    runtime::Session session;
    std::mutex inference;
    std::atomic<int> connections{0};
};

struct HttpRequest {
    std::string method, path, host, origin, content_type, body;
};

[[nodiscard]] std::string utc_timestamp() {
    const std::time_t now = std::time(nullptr);
    std::tm value{};
    if (::gmtime_r(&now, &value) == nullptr) return "1970-01-01T00:00:00Z";
    char buffer[32]{};
    if (std::strftime(buffer, sizeof(buffer), "%Y-%m-%dT%H:%M:%SZ", &value) == 0)
        return "1970-01-01T00:00:00Z";
    return buffer;
}

[[nodiscard]] const json::Value* setting(const json::Value& root, const std::string& key) {
    if (const auto* direct = root.find(key)) return direct;
    if (const auto* options = root.find("options")) return options->find(key);
    return nullptr;
}

[[nodiscard]] bool boolean_setting(const json::Value& root, const std::string& key,
    const bool fallback) {
    const auto* value = setting(root, key);
    if (value == nullptr) return fallback;
    const auto* result = std::get_if<bool>(&value->data);
    if (result == nullptr) throw std::invalid_argument(key + " must be a boolean");
    return *result;
}

[[nodiscard]] std::string string_setting(const json::Value& root, const std::string& key) {
    const auto* value = root.find(key);
    const auto* result = value == nullptr ? nullptr : std::get_if<std::string>(&value->data);
    if (result == nullptr) throw std::invalid_argument(key + " must be a string");
    return *result;
}

[[nodiscard]] std::vector<std::string> string_array_setting(
    const json::Value& root, const std::string& key) {
    const auto* value = setting(root, key);
    if (value == nullptr) return {};
    const auto* array = std::get_if<std::shared_ptr<json::Array>>(&value->data);
    if (array == nullptr || (*array)->size() > 32)
        throw std::invalid_argument(key + " must be an array with at most 32 strings");
    std::vector<std::string> result;
    result.reserve((*array)->size());
    for (const auto& item : **array) {
        const auto* text = std::get_if<std::string>(&item.data);
        if (text == nullptr || text->empty() || text->size() > 256)
            throw std::invalid_argument(key + " entries must be nonempty strings of at most 256 bytes");
        result.push_back(*text);
    }
    return result;
}

void validate_model(const json::Value& root, const std::string& loaded_model) {
    const auto* value = root.find("model");
    const auto* requested = value == nullptr ? nullptr : std::get_if<std::string>(&value->data);
    if (requested == nullptr || *requested != loaded_model)
        throw std::invalid_argument("model is missing or does not match the model loaded by this server");
}

bool send_all(const int client, std::string_view data) {
    while (!data.empty()) {
        const auto sent = ::send(client, data.data(), data.size(), MSG_NOSIGNAL);
        if (sent <= 0) return false;
        data.remove_prefix(static_cast<std::size_t>(sent));
    }
    return true;
}

void respond(const int client, const std::string_view status, const std::string_view type,
    const std::string_view body) {
    std::string head = "HTTP/1.1 " + std::string(status) + "\r\nContent-Type: " + std::string(type)
        + "\r\nContent-Length: " + std::to_string(body.size())
        + "\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nConnection: close\r\n\r\n";
    if (send_all(client, head)) (void)send_all(client, body);
}

void error(const int client, const std::string_view status, const std::string_view message) {
    respond(client, status, "application/json",
        "{\"error\":{\"message\":" + json::quote(chat::sanitize_utf8(message)) + "}}");
}

[[nodiscard]] std::optional<HttpRequest> read_request(const int client) {
    std::string data;
    char buffer[4096];
    const auto receive = [&] {
        const auto count = ::recv(client, buffer, sizeof(buffer), 0);
        if (count <= 0) return false;
        data.append(buffer, static_cast<std::size_t>(count));
        return true;
    };
    std::size_t end = 0;
    while ((end = data.find("\r\n\r\n")) == std::string::npos) {
        if (data.size() > kMaxHeader || !receive()) return std::nullopt;
    }
    if (end > kMaxHeader) return std::nullopt;

    HttpRequest request;
    const std::size_t first_space = data.find(' ');
    const std::size_t second_space = data.find(' ', first_space + 1);
    if (first_space == std::string::npos || second_space == std::string::npos || second_space > end) {
        return std::nullopt;
    }
    request.method = data.substr(0, first_space);
    request.path = data.substr(first_space + 1, second_space - first_space - 1);

    std::size_t length = 0;
    for (std::size_t line = data.find("\r\n") + 2; line < end + 2; line = data.find("\r\n", line) + 2) {
        const std::size_t stop = data.find("\r\n", line);
        const std::size_t colon = data.find(':', line);
        if (colon == std::string::npos || colon > stop) continue;
        std::string name = data.substr(line, colon - line);
        std::transform(name.begin(), name.end(), name.begin(),
            [](const unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
        std::size_t start = colon + 1;
        while (start < stop && data[start] == ' ') ++start;
        const std::string value = data.substr(start, stop - start);
        if (name == "host") request.host = value;
        else if (name == "origin") request.origin = value;
        else if (name == "content-type") request.content_type = value;
        else if (name == "content-length") {
            if (value.empty() || value.size() > 8
                || value.find_first_not_of("0123456789") != std::string::npos) return std::nullopt;
            length = std::stoul(value);
        }
    }
    if (length > kMaxBody) return std::nullopt;
    while (data.size() < end + 4 + length) {
        if (!receive()) return std::nullopt;
    }
    request.body = data.substr(end + 4, length);
    return request;
}

[[nodiscard]] double number(const json::Value& root, const std::string& key,
    const double fallback, const double low, const double high) {
    const json::Value* value = setting(root, key);
    if (value == nullptr) return fallback;
    const auto* result = std::get_if<double>(&value->data);
    if (result == nullptr || !(*result >= low && *result <= high)) {
        throw std::invalid_argument(key + " is out of range");
    }
    return *result;
}

[[nodiscard]] std::vector<chat::Message> messages(const json::Value& root) {
    const json::Value* list = root.find("messages");
    const auto* array = list == nullptr ? nullptr : std::get_if<std::shared_ptr<json::Array>>(&list->data);
    if (array == nullptr || (*array)->empty()) throw std::invalid_argument("messages must be a nonempty array");
    std::vector<chat::Message> out;
    for (const auto& item : **array) {
        const json::Value* role = item.find("role");
        const json::Value* content = item.find("content");
        const auto* role_text = role ? std::get_if<std::string>(&role->data) : nullptr;
        const auto* content_text = content ? std::get_if<std::string>(&content->data) : nullptr;
        if (role_text == nullptr || content_text == nullptr
            || (*role_text != "system" && *role_text != "user" && *role_text != "assistant")) {
            throw std::invalid_argument("each message needs a role and string content");
        }
        out.push_back({*role_text, *content_text});
    }
    return out;
}

void complete(State& state, const int client, const std::string& body) {
    const json::Value root = json::Parser(body).parse();
    runtime::Request request = state.defaults;
    request.max_new_tokens = static_cast<std::size_t>(number(root, "max_tokens",
        static_cast<double>(request.max_new_tokens), 1, 32768));
    request.sampling.temperature = static_cast<float>(
        number(root, "temperature", request.sampling.temperature, 0, 2));
    request.sampling.top_p = static_cast<float>(number(root, "top_p", request.sampling.top_p, 0.001, 1));
    request.sampling.seed = static_cast<std::uint64_t>(number(root, "seed",
        static_cast<double>(std::time(nullptr)), 0, 9e15));
    bool stream = false;
    if (const json::Value* value = root.find("stream")) {
        if (const auto* flag = std::get_if<bool>(&value->data)) stream = *flag;
    }
    const auto history = messages(root);

    const std::lock_guard lock(state.inference);
    const auto& tokenizer = state.checkpoint.tokenizer;
    const auto prompt = tokenizer.encode(chat::format_chatml(history), {tokenizer.adds_bos(), false});
    if (prompt.size() >= state.session.context_size()) {
        throw std::invalid_argument("conversation is longer than the context window; start a new chat");
    }
    const std::string model = json::quote(state.model_name);
    const std::string created = std::to_string(std::time(nullptr));
    const auto chunk = [&](const std::string& delta, const std::string& reason) {
        return send_all(client, "data: {\"id\":\"chatcmpl-ember\",\"object\":\"chat.completion.chunk\",\"created\":"
            + created + ",\"model\":" + model + ",\"choices\":[{\"index\":0,\"delta\":" + delta
            + ",\"finish_reason\":" + reason + "}]}\n\n");
    };

    if (!stream) {
        const auto reply = state.session.generate(prompt, request);
        respond(client, "200 OK", "application/json",
            "{\"id\":\"chatcmpl-ember\",\"object\":\"chat.completion\",\"created\":" + created
            + ",\"model\":" + model + ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":"
            + json::quote(reply.text) + "},\"finish_reason\":\"" + (reply.truncated ? "length" : "stop")
            + "\"}],\"usage\":{\"prompt_tokens\":" + std::to_string(reply.prompt_tokens)
            + ",\"completion_tokens\":" + std::to_string(reply.completion_tokens)
            + ",\"total_tokens\":" + std::to_string(reply.prompt_tokens + reply.completion_tokens) + "}}");
        return;
    }
    if (!send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            "Cache-Control: no-store\r\nConnection: close\r\n\r\n")) return;
    if (!chunk("{\"role\":\"assistant\"}", "null")) return;
    try {
        // A failed send means the client left, which cancels generation.
        const auto reply = state.session.generate(prompt, request, [&](const std::string_view text) {
            return chunk("{\"content\":" + json::quote(text) + "}", "null");
        });
        (void)chunk("{}", reply.truncated ? "\"length\"" : "\"stop\"");
        (void)send_all(client, "data: [DONE]\n\n");
    } catch (const std::exception& failure) {
        (void)send_all(client, "data: {\"error\":{\"message\":" + json::quote(failure.what()) + "}}\n\n");
    }
}

void ollama_complete(State& state, const int client, const std::string& body,
    const bool is_chat) {
    const json::Value root = json::Parser(body).parse();
    runtime::Request request = state.defaults;
    request.max_new_tokens = static_cast<std::size_t>(number(root, "num_predict",
        static_cast<double>(request.max_new_tokens), 1, 32768));
    request.sampling.temperature = static_cast<float>(number(root, "temperature",
        request.sampling.temperature, 0, 2));
    request.sampling.top_p = static_cast<float>(number(root, "top_p", request.sampling.top_p, 0.001, 1));
    request.sampling.top_k = static_cast<std::size_t>(number(root, "top_k",
        static_cast<double>(request.sampling.top_k), 1, 1000));
    request.sampling.seed = static_cast<std::uint64_t>(number(root, "seed",
        static_cast<double>(std::time(nullptr)), 0, 9e15));
    request.sampling.repetition_penalty = static_cast<float>(number(root, "repeat_penalty",
        request.sampling.repetition_penalty, 0.01, 10.0));
    request.stop = string_array_setting(root, "stop");
    const bool stream = boolean_setting(root, "stream", true);
    validate_model(root, state.model_name);

    const auto& tokenizer = state.checkpoint.tokenizer;
    std::string prompt_text = is_chat
        ? chat::format_chatml(messages(root)) : string_setting(root, "prompt");
    if (!is_chat) {
        if (const auto* system = root.find("system")) {
            const auto* system_text = std::get_if<std::string>(&system->data);
            if (system_text == nullptr) throw std::invalid_argument("system must be a string");
            if (!system_text->empty()) prompt_text = *system_text + "\n" + prompt_text;
        }
    }
    const auto prompt = tokenizer.encode(prompt_text, {tokenizer.adds_bos(), false});
    if (prompt.empty() || prompt.size() >= state.session.context_size())
        throw std::invalid_argument("prompt is empty or longer than the context window");

    const std::lock_guard lock(state.inference);
    const std::string model = json::quote(state.model_name);
    const std::string created = json::quote(utc_timestamp());
    const auto emit = [&](const std::string_view text) {
        if (is_chat) {
            return send_all(client, "{\"model\":" + model + ",\"created_at\":" + created
                + ",\"message\":{\"role\":\"assistant\",\"content\":"
                + json::quote(text) + "},\"done\":false}\n");
        }
        return send_all(client, "{\"model\":" + model + ",\"created_at\":" + created
            + ",\"response\":" + json::quote(text) + ",\"done\":false}\n");
    };

    if (stream && !send_all(client, "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\n"
            "Cache-Control: no-store\r\nX-Content-Type-Options: nosniff\r\nConnection: close\r\n\r\n"))
        return;

    const auto reply = state.session.generate(prompt, request,
        stream ? runtime::TextCallback([&](const std::string_view piece) { return emit(piece); })
               : runtime::TextCallback{});
    std::string final = "{\"model\":" + model + ",\"created_at\":" + created;
    if (is_chat) {
        final += ",\"message\":{\"role\":\"assistant\",\"content\":"
            + json::quote(reply.text) + "}";
    } else {
        final += ",\"response\":" + json::quote(reply.text);
    }
    final += ",\"done\":true,\"done_reason\":"
        + json::quote(reply.truncated ? "length" : "stop")
        + ",\"prompt_eval_count\":" + std::to_string(reply.prompt_tokens)
        + ",\"eval_count\":" + std::to_string(reply.completion_tokens) + "}";
    if (stream) (void)send_all(client, final + "\n");
    else respond(client, "200 OK", "application/json", final);
}

[[nodiscard]] std::size_t parameter_count(const architectures::qwen2::ModelWeights& weights) {
    const auto projection_count = [](const architectures::qwen2::ProjectionWeights& projection) {
        return projection.weight.size() + (projection.bias ? projection.bias->size() : 0U);
    };
    std::size_t count = weights.token_embeddings.size() + weights.final_norm_weight.size();
    if (weights.lm_head_weight) count += weights.lm_head_weight->size();
    for (const auto& layer : weights.decoder_layers) {
        count += layer.input_layer_norm_weight.size() + layer.post_attention_layer_norm_weight.size();
        count += projection_count(layer.query_projection) + projection_count(layer.key_projection)
            + projection_count(layer.value_projection) + projection_count(layer.output_projection);
        count += layer.mlp.gate_projection.size() + layer.mlp.up_projection.size()
            + layer.mlp.down_projection.size();
        if (layer.mlp.gate_bias) count += layer.mlp.gate_bias->size();
        if (layer.mlp.up_bias) count += layer.mlp.up_bias->size();
        if (layer.mlp.down_bias) count += layer.mlp.down_bias->size();
    }
    return count;
}

[[nodiscard]] std::string parameter_size(const std::size_t count) {
    if (count >= 1'000'000'000U) return std::to_string((count + 50'000'000U) / 100'000'000U / 10.0) + "B";
    return std::to_string((count + 500'000U) / 1'000'000U) + "M";
}

[[nodiscard]] std::string ollama_model_record(const State& state) {
    const auto& config = state.checkpoint.model.config;
    const std::string model = json::quote(state.model_name);
    const std::string created = json::quote(utc_timestamp());
    const auto bytes = std::filesystem::file_size(state.model_path);
    const std::string params = json::quote(parameter_size(parameter_count(state.checkpoint.model.weights)));
    const std::string details = "{\"parent_model\":\"\",\"format\":\"gguf\","
        "\"family\":\"qwen2\",\"families\":[\"qwen2\"],\"parameter_size\":" + params + ","
        "\"quantization_level\":\"\"}";
    return "{\"name\":" + model + ",\"model\":" + model
        + ",\"modified_at\":" + created + ",\"size\":" + std::to_string(bytes)
        + ",\"details\":" + details + ",\"model_info\":{\"general.architecture\":\"qwen2\","
        "\"qwen2.embedding_length\":" + std::to_string(config.decoder_layer.hidden_size)
        + ",\"qwen2.block_count\":" + std::to_string(config.layer_count) + "}}";
}

void handle(State& state, const int client) {
    const auto request = read_request(client);
    if (!request) return error(client, "400 Bad Request", "malformed or oversized request");

    // Reject DNS rebinding and requests made by other websites.
    const std::string port = std::to_string(state.port);
    const std::string by_ip = "127.0.0.1:" + port;
    const std::string by_name = "localhost:" + port;
    if (request->host != by_ip && request->host != by_name) return error(client, "403 Forbidden", "bad host");
    if (!request->origin.empty() && request->origin != "http://" + by_ip
        && request->origin != "http://" + by_name) return error(client, "403 Forbidden", "bad origin");

    if (request->method == "GET" && request->path == "/") {
        return respond(client, "200 OK", "text/html; charset=utf-8", kWebUi);
    }
    if (request->method == "GET" && request->path == "/health") {
        return respond(client, "200 OK", "application/json", "{\"status\":\"ok\"}");
    }
    if (request->method == "GET" && request->path == "/v1/models") {
        return respond(client, "200 OK", "application/json",
            "{\"object\":\"list\",\"data\":[{\"id\":" + json::quote(state.model_name)
            + ",\"object\":\"model\",\"owned_by\":\"local\"}]}" );
    }
    if (request->method == "GET" && request->path == "/api/version") {
        return respond(client, "200 OK", "application/json", "{\"version\":\"1.0.0\"}");
    }
    if (request->method == "GET" && (request->path == "/api/tags" || request->path == "/api/ps")) {
        return respond(client, "200 OK", "application/json",
            "{\"models\":[" + ollama_model_record(state) + "]}");
    }
    if (request->method == "POST" && request->path == "/api/show") {
        if (!request->content_type.starts_with("application/json"))
            return error(client, "415 Unsupported Media Type", "use application/json");
        try {
            const json::Value root = json::Parser(request->body).parse();
            const std::string name = string_setting(root, "model");
            if (name != state.model_name) return error(client, "404 Not Found", "model not loaded");
            const auto& config = state.checkpoint.model.config;
            return respond(client, "200 OK", "application/json",
                "{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\","
                "\"details\":{\"format\":\"gguf\",\"family\":\"qwen2\","
                "\"families\":[\"qwen2\"],\"parameter_size\":"
                + json::quote(parameter_size(parameter_count(state.checkpoint.model.weights)))
                + ",\"quantization_level\":\"\"},"
                "\"model_info\":{\"general.architecture\":\"qwen2\","
                "\"qwen2.embedding_length\":" + std::to_string(config.decoder_layer.hidden_size)
                + ",\"qwen2.block_count\":" + std::to_string(config.layer_count) + "}}");
        } catch (const std::invalid_argument& failure) {
            return error(client, "400 Bad Request", failure.what());
        }
    }
    if (request->method == "POST" && (request->path == "/api/generate" || request->path == "/api/chat")) {
        if (!request->content_type.starts_with("application/json"))
            return error(client, "415 Unsupported Media Type", "use application/json");
        try {
            return ollama_complete(state, client, request->body, request->path == "/api/chat");
        } catch (const std::invalid_argument& failure) {
            return error(client, "400 Bad Request", failure.what());
        }
    }
    if (request->method == "POST" && request->path == "/v1/chat/completions") {
        if (!request->content_type.starts_with("application/json")) {
            return error(client, "415 Unsupported Media Type", "use application/json");
        }
        try {
            return complete(state, client, request->body);
        } catch (const std::invalid_argument& failure) {
            return error(client, "400 Bad Request", failure.what());
        }
    }
    error(client, "404 Not Found", "not found");
}

}  // namespace

void serve(const architectures::qwen2::LoadedCheckpoint& checkpoint, const std::string& model_name,
    const std::filesystem::path& model_path, const std::uint16_t port,
    const std::size_t context_size, const runtime::Request& defaults) {
    State state{checkpoint, model_name, model_path, port, defaults,
        runtime::Session(checkpoint, context_size), {}, {}};

    const int listener = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listener < 0) throw std::runtime_error("cannot create socket");
    const int yes = 1;
    (void)::setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) != 0
        || ::listen(listener, 16) != 0) {
        ::close(listener);
        throw std::runtime_error("cannot listen on port " + std::to_string(port));
    }
    std::cout << "Ember is running at http://127.0.0.1:" << port << "  (Ctrl+C to stop)" << std::endl;

    for (;;) {
        const int client = ::accept(listener, nullptr, nullptr);
        if (client < 0) continue;
        const timeval timeout{15, 0};
        (void)::setsockopt(client, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
        (void)::setsockopt(client, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
        if (++state.connections > 16) {
            --state.connections;
            ::close(client);
            continue;
        }
        std::thread([&state, client] {
            try {
                handle(state, client);
            } catch (const std::exception& failure) {
                error(client, "500 Internal Server Error", failure.what());
            }
            ::close(client);
            --state.connections;
        }).detach();
    }
}

}  // namespace ember::server
