#include "ember/architectures/qwen2/checkpoint.hpp"
#include "ember/architectures/qwen2/generation.hpp"
#include "ember/architectures/qwen2/gguf_loader.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

class Writer final {
public:
    void u8(std::uint8_t value) { bytes.push_back(static_cast<std::byte>(value)); }
    void u32(std::uint32_t value) {
        for (unsigned int i = 0; i < 4; ++i) u8(static_cast<std::uint8_t>(value >> (i * 8U)));
    }
    void u64(std::uint64_t value) {
        for (unsigned int i = 0; i < 8; ++i) u8(static_cast<std::uint8_t>(value >> (i * 8U)));
    }
    void f32(float value) { u32(std::bit_cast<std::uint32_t>(value)); }
    void string(const std::string& value) {
        u64(value.size());
        for (unsigned char ch : value) u8(ch);
    }
    void align(std::size_t boundary) {
        while (bytes.size() % boundary != 0) u8(0);
    }
    std::vector<std::byte> bytes;
};

struct TensorFixture {
    std::string name;
    std::vector<std::uint64_t> dimensions; // GGUF fastest dimension first.
    std::size_t elements;
};

std::vector<std::byte> make_tiny_qwen2(const bool wide_head = false) {
    // With wide_head, qwen2.attention.head_dim=4 while hidden/heads=2, so
    // the query projection has 2*4=8 outputs and each KV head has 4
    // features (GGUF dimensions below are fastest-first [in, out]).
    const std::vector<TensorFixture> tensors{
        {"token_embd.weight", {4, 5}, 20},
        {"blk.0.attn_norm.weight", {4}, 4},
        {"blk.0.attn_q.weight", wide_head ? std::vector<std::uint64_t>{4, 8}
                                          : std::vector<std::uint64_t>{4, 4},
         wide_head ? 32U : 16U},
        {"blk.0.attn_k.weight", wide_head ? std::vector<std::uint64_t>{4, 4}
                                          : std::vector<std::uint64_t>{4, 2},
         wide_head ? 16U : 8U},
        {"blk.0.attn_v.weight", wide_head ? std::vector<std::uint64_t>{4, 4}
                                          : std::vector<std::uint64_t>{4, 2},
         wide_head ? 16U : 8U},
        {"blk.0.attn_output.weight", wide_head ? std::vector<std::uint64_t>{8, 4}
                                               : std::vector<std::uint64_t>{4, 4},
         wide_head ? 32U : 16U},
        {"blk.0.ffn_norm.weight", {4}, 4},
        {"blk.0.ffn_gate.weight", {4, 6}, 24},
        {"blk.0.ffn_up.weight", {4, 6}, 24},
        {"blk.0.ffn_down.weight", {6, 4}, 24},
        {"output_norm.weight", {4}, 4},
    };

    std::vector<std::uint64_t> offsets;
    std::uint64_t next_offset = 0;
    for (const auto& tensor : tensors) {
        next_offset = (next_offset + 31U) & ~std::uint64_t{31U};
        offsets.push_back(next_offset);
        next_offset += static_cast<std::uint64_t>(tensor.elements) * 4U;
    }

    Writer writer;
    for (const char ch : std::string("GGUF")) writer.u8(static_cast<std::uint8_t>(ch));
    writer.u32(3);
    writer.u64(tensors.size());
    writer.u64(12);

    writer.string("general.alignment"); writer.u32(4); writer.u32(32);
    writer.string("general.architecture"); writer.u32(8); writer.string("qwen2");
    writer.string("qwen2.embedding_length"); writer.u32(4); writer.u32(4);
    writer.string("qwen2.block_count"); writer.u32(4); writer.u32(1);
    writer.string("qwen2.feed_forward_length"); writer.u32(4); writer.u32(6);
    writer.string("qwen2.attention.head_count"); writer.u32(4); writer.u32(2);
    writer.string("qwen2.attention.head_count_kv"); writer.u32(4); writer.u32(1);
    if (wide_head) {
        writer.string("qwen2.attention.head_dim"); writer.u32(4); writer.u32(4);
    }
    writer.string("qwen2.attention.layer_norm_rms_epsilon"); writer.u32(6); writer.f32(1.0e-6F);
    // Replace the metadata count above with a ninth entry for the RoPE base.
    // The writer is still a byte buffer, so patch the count in place below.
    writer.string("qwen2.rope.freq_base"); writer.u32(6); writer.f32(1000000.0F);
    writer.string("tokenizer.ggml.model"); writer.u32(8); writer.string("gpt2");
    writer.string("tokenizer.ggml.pre"); writer.u32(8); writer.string("qwen2");
    writer.string("tokenizer.ggml.tokens");
    writer.u32(9); writer.u32(8); writer.u64(5);
    writer.string("a"); writer.string("b"); writer.string("c"); writer.string("d"); writer.string("e");
    const std::uint64_t metadata_count = wide_head ? 13U : 12U;
    for (unsigned int i = 0; i < 8; ++i) {
        writer.bytes[16U + i] = static_cast<std::byte>(metadata_count >> (i * 8U));
    }

    for (std::size_t index = 0; index < tensors.size(); ++index) {
        const auto& tensor = tensors[index];
        writer.string(tensor.name);
        writer.u32(static_cast<std::uint32_t>(tensor.dimensions.size()));
        for (const auto dimension : tensor.dimensions) writer.u64(dimension);
        writer.u32(0); // GGUF F32
        writer.u64(offsets[index]);
    }

    writer.align(32);
    for (std::size_t index = 0; index < tensors.size(); ++index) {
        writer.align(32);
        for (std::size_t element = 0; element < tensors[index].elements; ++element) {
            const bool norm = tensors[index].name.find("norm.weight") != std::string::npos;
            writer.f32(norm ? 1.0F : 0.0F);
        }
    }
    return std::move(writer.bytes);
}

void test_loads_tiny_qwen2_checkpoint_and_runs_forward() {
    const auto bytes = make_tiny_qwen2();
    const auto loaded = ember::architectures::qwen2::load_gguf_model(bytes);
    if (loaded.config.layer_count != 1
        || loaded.config.decoder_layer.hidden_size != 4
        || loaded.config.decoder_layer.attention_heads != 2
        || loaded.config.decoder_layer.key_value_heads != 1
        || loaded.weights.token_embeddings.shape() != ember::Shape{5, 4}
        || loaded.weights.decoder_layers.size() != 1
        || loaded.weights.decoder_layers[0].query_projection.weight.shape() != ember::Shape{4, 4}
        || loaded.weights.decoder_layers[0].key_projection.weight.shape() != ember::Shape{2, 4}
        || loaded.weights.decoder_layers[0].mlp.gate_projection.shape() != ember::Shape{6, 4}
        || loaded.weights.lm_head_weight.has_value()) {
        throw std::runtime_error("tiny Qwen2 GGUF checkpoint loaded with incorrect metadata or shapes");
    }

    const std::vector<std::uint32_t> token_ids{0, 3};
    const auto logits = ember::architectures::qwen2::forward_logits(
        token_ids, loaded.config, loaded.weights);
    if (logits.shape() != ember::Shape{2, 5}) {
        throw std::runtime_error("tiny Qwen2 checkpoint produced logits with the wrong shape");
    }
    for (const float value : logits.values()) {
        if (!std::isfinite(value)) throw std::runtime_error("tiny Qwen2 logits are not finite");
    }

    const auto checkpoint = ember::architectures::qwen2::load_checkpoint(bytes);
    if (checkpoint.tokenizer.vocabulary_size() != 5) {
        throw std::runtime_error("combined checkpoint tokenizer vocabulary is inconsistent");
    }
    const std::string generated = ember::architectures::qwen2::generate_greedy_text(
        "a", checkpoint, 2);
    if (generated != "aa") {
        throw std::runtime_error("tokenizer-aware generation did not decode the expected synthetic text");
    }
}

void test_loads_qwen2_with_explicit_head_dimension() {
    const auto bytes = make_tiny_qwen2(true);
    const auto loaded = ember::architectures::qwen2::load_gguf_model(bytes);
    const auto& layer = loaded.weights.decoder_layers.at(0);
    if (loaded.config.decoder_layer.head_dimension != 4
        || loaded.config.decoder_layer.hidden_size != 4
        || layer.query_projection.weight.shape() != ember::Shape{8, 4}
        || layer.key_projection.weight.shape() != ember::Shape{4, 4}
        || layer.value_projection.weight.shape() != ember::Shape{4, 4}
        || layer.output_projection.weight.shape() != ember::Shape{4, 8}) {
        throw std::runtime_error("explicit head_dim metadata was not honored by the loader");
    }
    const std::vector<std::uint32_t> token_ids{0, 3};
    const auto logits = ember::architectures::qwen2::forward_logits(
        token_ids, loaded.config, loaded.weights);
    if (logits.shape() != ember::Shape{2, 5}) {
        throw std::runtime_error("wide-head checkpoint produced logits with the wrong shape");
    }
    for (const float value : logits.values()) {
        if (!std::isfinite(value)) throw std::runtime_error("wide-head logits are not finite");
    }
}

void test_rejects_non_qwen2_gguf() {
    auto bytes = make_tiny_qwen2();
    // The architecture string occurs in the metadata payload. Replace its first byte.
    const std::string needle = "qwen2";
    const auto found = std::search(bytes.begin(), bytes.end(), needle.begin(), needle.end(),
        [](std::byte left, char right) { return std::to_integer<unsigned char>(left) == static_cast<unsigned char>(right); });
    if (found == bytes.end()) throw std::runtime_error("fixture architecture marker not found");
    *found = static_cast<std::byte>('l');
    try {
        (void)ember::architectures::qwen2::load_gguf_model(bytes);
    } catch (const ember::formats::GgufError&) {
        return;
    }
    throw std::runtime_error("loader accepted a non-Qwen2 architecture");
}

}  // namespace

int main() {
    try {
        test_loads_tiny_qwen2_checkpoint_and_runs_forward();
        test_loads_qwen2_with_explicit_head_dimension();
        test_rejects_non_qwen2_gguf();
        std::cout << "3/3 Qwen2 GGUF loader tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[FAIL] Qwen2 GGUF loader: " << error.what() << '\n';
        return 1;
    }
}
