#pragma once

#include <filesystem>
#include <string>

namespace ember::models {

/// Accepts a file path, a catalog name, or a filename in the model directory.
[[nodiscard]] std::filesystem::path resolve(const std::string& name);
void pull(const std::string& name);
void list();
void remove(const std::string& name);

}  // namespace ember::models
