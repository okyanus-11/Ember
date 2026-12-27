// Development/validation tool (not installed): dump Ember logits and
// per-layer hidden states for a fixed token-id sequence, for comparison
// against the independent reference in tests/reference/.
// Usage: ember_logit_dump MODEL.gguf OUTDIR id,id,...
#include "ember/architectures/qwen2/gguf_loader.hpp"
#include "ember/architectures/qwen2/model.hpp"
#include "ember/ops/embedding.hpp"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen2 = ember::architectures::qwen2;

namespace {

void write_binary(const std::string& path, const ember::Tensor& tensor) {
    std::ofstream output(path, std::ios::binary);
    if (!output) throw std::runtime_error("cannot write " + path);
    output.write(reinterpret_cast<const char*>(tensor.values().data()),
        static_cast<std::streamsize>(tensor.values().size() * sizeof(float)));
    if (!output) throw std::runtime_error("failed while writing " + path);
}

[[nodiscard]] std::vector<std::uint32_t> parse_ids(const std::string& text) {
    std::vector<std::uint32_t> ids;
    std::size_t start = 0;
    while (start <= text.size()) {
        const auto comma = text.find(',', start);
        ids.push_back(static_cast<std::uint32_t>(
            std::stoul(text.substr(start, comma - start))));
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4) {
            std::cerr << "usage: ember_logit_dump MODEL OUTDIR id,id,...\n";
            return 2;
        }
        const std::string out_prefix = argv[2];
        const std::vector<std::uint32_t> token_ids = parse_ids(argv[3]);

        std::ifstream input(argv[1], std::ios::binary | std::ios::ate);
        const auto size = static_cast<std::size_t>(input.tellg());
        if (size == 0) throw std::runtime_error("cannot read model file");
        std::vector<std::byte> bytes(size);
        input.seekg(0);
        input.read(reinterpret_cast<char*>(bytes.data()),
            static_cast<std::streamsize>(size));
        const auto loaded = qwen2::load_gguf_model(bytes);
        const auto& config = loaded.config;
        const auto& weights = loaded.weights;

        // Full-prefill API.
        const ember::Tensor prefill =
            qwen2::forward_logits(token_ids, config, weights);
        write_binary(out_prefix + "/logits_prefill.bin", prefill);

        // Incremental KV-cached API, one token at a time.
        {
            qwen2::KvCache cache;
            std::vector<float> all;
            all.reserve(prefill.size());
            for (const auto id : token_ids) {
                const ember::Tensor step =
                    qwen2::forward_token_logits(id, config, weights, cache);
                all.insert(all.end(), step.values().begin(), step.values().end());
            }
            write_binary(out_prefix + "/logits_incremental.bin",
                ember::Tensor(prefill.shape(), std::move(all)));
        }

        // Per-layer hidden states, chaining the public decoder layer.
        ember::Tensor hidden =
            ember::ops::embedding_lookup(weights.token_embeddings, token_ids);
        write_binary(out_prefix + "/hidden_embed.bin", hidden);
        for (std::size_t layer = 0; layer < weights.decoder_layers.size(); ++layer) {
            hidden = qwen2::decoder_layer(hidden, config.decoder_layer,
                weights.decoder_layers[layer]);
            char name[64];
            std::snprintf(name, sizeof(name), "/hidden_layer%02zu.bin", layer);
            write_binary(out_prefix + name, hidden);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ember_logit_dump: " << error.what() << '\n';
        return 1;
    }
}
