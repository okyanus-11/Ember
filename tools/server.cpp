#include "server.hpp"

#include "json.hpp"
#include "web_ui.hpp"

#include "ember/chat/chatml.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <ctime>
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
    std::uint16_t port;
    runtime::Request defaults;
    runtime::Session session;
    std::mutex inference;
    std::atomic<int> connections{0};
};

struct HttpRequest {
    std::string method, path, host, origin, content_type, body;
};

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
    const json::Value* value = root.find(key);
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
            + ",\"object\":\"model\",\"owned_by\":\"local\"}]}");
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
    const std::uint16_t port, const std::size_t context_size, const runtime::Request& defaults) {
    State state{checkpoint, model_name, port, defaults,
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
