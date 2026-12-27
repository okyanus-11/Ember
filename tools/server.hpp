#pragma once

#include "ember/runtime/session.hpp"

#include <cstdint>
#include <filesystem>
#include <string>

namespace ember::server {

/// Serve the web UI plus Ollama-style and OpenAI-compatible API subsets on 127.0.0.1. Blocks.
void serve(const architectures::qwen2::LoadedCheckpoint& checkpoint,
    const std::string& model_name, const std::filesystem::path& model_path,
    std::uint16_t port, std::size_t context_size, const runtime::Request& defaults);

}  // namespace ember::server
