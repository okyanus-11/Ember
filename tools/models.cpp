#include "models.hpp"

#include <array>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

#include <spawn.h>
#include <sys/wait.h>

extern char** environ;

namespace ember::models {
namespace {

namespace fs = std::filesystem;

struct Entry {
    const char* name;
    const char* file;
    const char* url;
    const char* sha256;
};

// Only checkpoints that Ember has actually loaded belong here.
constexpr std::array<Entry, 1> kCatalog{{
    {"qwen2.5-0.5b", "qwen2.5-0.5b-instruct-q4_0.gguf",
        "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/9217f5d/qwen2.5-0.5b-instruct-q4_0.gguf",
        "7671c0c304e6ce5a7fc577bcb12aba01e2c155cc2efd29b2213c95b18edaf6ed"},
}};

[[nodiscard]] fs::path directory() {
    if (const char* home = std::getenv("EMBER_HOME"); home != nullptr && *home != '\0') {
        return fs::path(home) / "models";
    }
    const char* home = std::getenv("HOME");
    if (home == nullptr) throw std::runtime_error("set HOME or EMBER_HOME");
    return fs::path(home) / ".ember" / "models";
}

// Runs a program directly, without a shell.
[[nodiscard]] bool execute(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    argv.push_back(nullptr);
    pid_t child = 0;
    if (posix_spawnp(&child, argv[0], nullptr, nullptr, argv.data(), environ) != 0) {
        throw std::runtime_error("cannot run " + arguments[0] + " (is it installed?)");
    }
    int status = 0;
    if (waitpid(child, &status, 0) != child) return false;
    return WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

[[nodiscard]] bool verified(const fs::path& file, const char* sha256) {
    const fs::path list = file.string() + ".sha256";
    std::ofstream(list) << sha256 << "  " << file.string() << '\n';
    const bool ok = execute({"sha256sum", "--check", "--status", list.string()});
    fs::remove(list);
    return ok;
}

}  // namespace

fs::path resolve(const std::string& name) {
    if (fs::is_regular_file(name)) return name;
    for (const auto& entry : kCatalog) {
        if (name == entry.name && fs::is_regular_file(directory() / entry.file)) {
            return directory() / entry.file;
        }
    }
    if (name == fs::path(name).filename() && fs::is_regular_file(directory() / name)) {
        return directory() / name;
    }
    throw std::runtime_error("model not found: " + name + " (try: ember pull qwen2.5-0.5b)");
}

void pull(const std::string& name) {
    for (const auto& entry : kCatalog) {
        if (name != entry.name) continue;
        fs::create_directories(directory());
        const fs::path target = directory() / entry.file;
        if (fs::exists(target)) {
            std::cout << "Already installed: " << target.string() << '\n';
            return;
        }
        const fs::path partial = target.string() + ".part";
        if (!fs::exists(partial) || !verified(partial, entry.sha256)) {
            if (!execute({"curl", "--fail", "--location", "--proto", "=https", "--continue-at", "-",
                    "--output", partial.string(), entry.url})) {
                throw std::runtime_error("download failed; run the command again to resume");
            }
            if (!verified(partial, entry.sha256)) {
                fs::remove(partial);
                throw std::runtime_error("checksum mismatch; the download was deleted");
            }
        }
        fs::rename(partial, target);
        std::cout << "Installed " << name << " at " << target.string() << '\n';
        return;
    }
    throw std::runtime_error("unknown model name; available: qwen2.5-0.5b");
}

void list() {
    if (!fs::is_directory(directory())) {
        std::cout << "No models installed. Try: ember pull qwen2.5-0.5b\n";
        return;
    }
    for (const auto& item : fs::directory_iterator(directory())) {
        if (item.is_regular_file() && item.path().extension() == ".gguf") {
            std::cout << item.path().filename().string() << "  "
                      << item.file_size() / (1024 * 1024) << " MiB\n";
        }
    }
}

void remove(const std::string& name) {
    fs::path file = fs::path(name).filename();
    for (const auto& entry : kCatalog) {
        if (name == entry.name) file = entry.file;
    }
    // Only ever delete .gguf files inside Ember's own model directory.
    if (file.extension() != ".gguf" || !fs::remove(directory() / file)) {
        throw std::runtime_error("no installed model named " + name);
    }
    std::cout << "Removed " << file.string() << '\n';
}

}  // namespace ember::models
