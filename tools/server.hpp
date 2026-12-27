#pragma once

#include "ember/runtime/session.hpp"

#include <cstdint>
#include <string>

namespace ember::server {

/// Serve the web UI and an OpenAI-compatible API on 127.0.0.1. Blocks.
void serve(const architectures::qwen2::LoadedCheckpoint& checkpoint,
    const std::string& model_name, std::uint16_t port, std::size_t context_size,
    const runtime::Request& defaults);

}  // namespace ember::server
