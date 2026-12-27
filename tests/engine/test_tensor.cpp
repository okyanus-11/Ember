#include "ember/formats/gguf.hpp"
#include "ember/graph/graph.hpp"
#include "ember/ops/activation.hpp"
#include "ember/ops/attention.hpp"
#include "ember/ops/linear.hpp"
#include "ember/architectures/qwen2/mlp.hpp"
#include "ember/architectures/qwen2/decoder_layer.hpp"
#include "ember/architectures/qwen2/lm_head.hpp"
#include "ember/architectures/qwen2/model.hpp"
#include "ember/ops/elementwise.hpp"
#include "ember/ops/embedding.hpp"
#include "ember/ops/matmul.hpp"
#include "ember/ops/normalization.hpp"
#include "ember/ops/reduction.hpp"
#include "ember/ops/rope.hpp"
#include "ember/ops/softmax.hpp"
#include "ember/tensor/tensor.hpp"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

ember::architectures::qwen2::DecoderLayerWeights make_identity_qwen2_decoder_weights();

struct GgufFixtureOptions {
    std::uint32_t version{3};
    std::uint32_t alignment{32};
    std::uint32_t alignment_type{4};
    std::uint64_t tensor_offset{0};
    std::uint32_t tensor_type{0};
    bool use_raw_tensor_payload{false};
    std::vector<std::uint8_t> raw_tensor_payload;
    std::uint32_t dimension_count{2};
    ember::Shape dimensions{2, 2};
    bool include_alignment{true};
    bool duplicate_metadata{false};
    bool malformed_array_type{false};
    bool truncate_tensor{false};
    bool null_tensor_name{false};
    bool include_tensor{true};
};

class GgufByteWriter final {
public:
    void u8(std::uint8_t value) { bytes_.push_back(static_cast<std::byte>(value)); }
    void u32(std::uint32_t value) {
        for (unsigned int i = 0; i < 4; ++i) u8(static_cast<std::uint8_t>((value >> (i * 8U)) & 0xffU));
    }
    void u64(std::uint64_t value) {
        for (unsigned int i = 0; i < 8; ++i) u8(static_cast<std::uint8_t>((value >> (i * 8U)) & 0xffU));
    }
    void string(std::string_view value) {
        u64(static_cast<std::uint64_t>(value.size()));
        for (const unsigned char ch : value) u8(ch);
    }
    void pad_to(std::size_t alignment) {
        while (bytes_.size() % alignment != 0) u8(0);
    }
    void f32(float value) { u32(std::bit_cast<std::uint32_t>(value)); }
    [[nodiscard]] std::vector<std::byte> take() && { return std::move(bytes_); }
private:
    std::vector<std::byte> bytes_;
};

[[nodiscard]] std::vector<std::byte> make_gguf_fixture(const GgufFixtureOptions& options = {}) {
    GgufByteWriter file;
    for (const char ch : std::string_view("GGUF")) file.u8(static_cast<std::uint8_t>(ch));

    std::uint64_t metadata_count = options.include_alignment ? 3 : 2;
    if (options.duplicate_metadata) ++metadata_count;
    file.u32(options.version);
    file.u64(options.include_tensor ? 1U : 0U);
    file.u64(metadata_count);

    if (options.include_alignment) {
        file.string("general.alignment");
        file.u32(options.alignment_type);
        file.u32(options.alignment);
    }
    file.string("general.architecture");
    file.u32(8);
    file.string("llama");
    file.string("tokenizer.ggml.tokens");
    file.u32(9);
    file.u32(options.malformed_array_type ? 99U : 8U);
    file.u64(2);
    file.string("alpha");
    file.string("beta");
    if (options.duplicate_metadata) {
        file.string("general.architecture");
        file.u32(8);
        file.string("duplicate");
    }

    if (options.include_tensor) {
        const std::string tensor_name = options.null_tensor_name ? std::string("w\0eight", 7) : "weight";
        file.string(tensor_name);
        file.u32(options.dimension_count);
        for (std::size_t i = 0; i < options.dimensions.size(); ++i) file.u64(options.dimensions[i]);
        file.u32(options.tensor_type);
        file.u64(options.tensor_offset);
        file.pad_to(32);
        if (options.use_raw_tensor_payload) {
            for (const std::uint8_t value : options.raw_tensor_payload) file.u8(value);
        } else {
            file.f32(1.0F);
            file.f32(2.0F);
            if (!options.truncate_tensor) {
                file.f32(3.0F);
                file.f32(4.0F);
            }
        }
    }
    return std::move(file).take();
}

struct TestCase {
    std::string_view name;
    void (*run)();
};

void check(const bool condition, const std::string_view expression, const int line) {
    if (!condition) {
        throw std::runtime_error(
            "line " + std::to_string(line) + ": check failed: " + std::string(expression));
    }
}

#define CHECK(expression) check(static_cast<bool>(expression), #expression, __LINE__)

template <typename Exception, typename Callable>
void expect_throws(Callable&& callable) {
    try {
        std::forward<Callable>(callable)();
    } catch (const Exception&) {
        return;
    } catch (const std::exception& error) {
        throw std::runtime_error("unexpected exception type: " + std::string(error.what()));
    }
    throw std::runtime_error("expected exception was not thrown");
}

void check_near(const float actual, const float expected, const float tolerance = 1.0e-5F) {
    CHECK(std::fabs(actual - expected) <= tolerance);
}

void constructs_zero_initialized_tensor() {
    const ember::Tensor tensor(ember::Shape{2, 3});
    CHECK(tensor.shape() == ember::Shape({2, 3}));
    CHECK(tensor.rank() == 2);
    CHECK(tensor.size() == 6);
    CHECK(!tensor.empty());
    for (const float value : tensor.values()) CHECK(value == 0.0F);
}

void constructs_scalar_and_empty_tensors() {
    const ember::Tensor scalar(ember::Shape{});
    CHECK(scalar.rank() == 0);
    CHECK(scalar.size() == 1);
    CHECK(scalar.at(0) == 0.0F);
    const ember::Tensor empty(ember::Shape{2, 0, 4});
    CHECK(empty.size() == 0);
    CHECK(empty.empty());
    const ember::Tensor empty_with_large_extents(
        ember::Shape{std::numeric_limits<std::size_t>::max(), 2, 0});
    CHECK(empty_with_large_extents.empty());
}

void rejects_data_with_incorrect_element_count() {
    expect_throws<std::invalid_argument>([] {
        const ember::Tensor invalid(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F});
        (void)invalid;
    });
}

void rejects_shape_size_overflow() {
    expect_throws<std::length_error>([] {
        const ember::Tensor invalid(
            ember::Shape{std::numeric_limits<std::size_t>::max(), 2});
        (void)invalid;
    });
}

void checks_index_bounds() {
    ember::Tensor tensor(ember::Shape{1}, std::vector<float>{3.0F});
    CHECK(tensor.at(0) == 3.0F);
    expect_throws<std::out_of_range>([&tensor] { (void)tensor.at(1); });
}

void adds_tensors_without_mutating_inputs() {
    const ember::Tensor left(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const ember::Tensor right(ember::Shape{2, 2}, std::vector<float>{5.0F, 6.0F, 7.0F, 8.0F});
    const ember::Tensor result = ember::ops::add(left, right);
    const std::array<float, 4> expected{6.0F, 8.0F, 10.0F, 12.0F};
    CHECK(result.shape() == left.shape());
    CHECK(result.size() == expected.size());
    for (std::size_t index = 0; index < expected.size(); ++index) {
        CHECK(result.at(index) == expected[index]);
    }
    CHECK(left.at(0) == 1.0F);
    CHECK(right.at(0) == 5.0F);
}

void adds_scalar_and_empty_tensors() {
    const ember::Tensor scalar_left(ember::Shape{}, std::vector<float>{2.5F});
    const ember::Tensor scalar_right(ember::Shape{}, std::vector<float>{1.5F});
    const ember::Tensor scalar_result = ember::ops::add(scalar_left, scalar_right);
    CHECK(scalar_result.at(0) == 4.0F);
    const ember::Tensor empty_left(ember::Shape{0});
    const ember::Tensor empty_right(ember::Shape{0});
    const ember::Tensor empty_result = ember::ops::add(empty_left, empty_right);
    CHECK(empty_result.empty());
}

void rejects_mismatched_addition_shapes() {
    const ember::Tensor left(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor right(ember::Shape{1, 2}, std::vector<float>{3.0F, 4.0F});
    expect_throws<std::invalid_argument>([&left, &right] {
        (void)ember::ops::add(left, right);
    });
}

void multiplies_rectangular_matrices() {
    const ember::Tensor left(ember::Shape{2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6});
    const ember::Tensor right(ember::Shape{3, 2}, std::vector<float>{7, 8, 9, 10, 11, 12});
    const ember::Tensor result = ember::ops::matmul(left, right);
    CHECK(result.shape() == ember::Shape({2, 2}));
    check_near(result.at(0), 58.0F);
    check_near(result.at(1), 64.0F);
    check_near(result.at(2), 139.0F);
    check_near(result.at(3), 154.0F);
}

void multiplies_non_square_output() {
    const ember::Tensor left(ember::Shape{3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6});
    const ember::Tensor right(ember::Shape{2, 4}, std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8});
    const ember::Tensor result = ember::ops::matmul(left, right);
    const std::array<float, 12> expected{11, 14, 17, 20, 23, 30, 37, 44, 35, 46, 57, 68};
    CHECK(result.shape() == ember::Shape({3, 4}));
    for (std::size_t index = 0; index < expected.size(); ++index) {
        check_near(result.at(index), expected[index]);
    }
}

void handles_zero_inner_dimension() {
    const ember::Tensor left(ember::Shape{2, 0});
    const ember::Tensor right(ember::Shape{0, 3});
    const ember::Tensor result = ember::ops::matmul(left, right);
    CHECK(result.shape() == ember::Shape({2, 3}));
    CHECK(result.size() == 6);
    for (const float value : result.values()) CHECK(value == 0.0F);
}

void handles_empty_output_dimensions() {
    const ember::Tensor no_rows(ember::Shape{0, 3});
    const ember::Tensor three_by_two(
        ember::Shape{3, 2}, std::vector<float>{1, 2, 3, 4, 5, 6});
    const ember::Tensor empty_rows = ember::ops::matmul(no_rows, three_by_two);
    CHECK(empty_rows.shape() == ember::Shape({0, 2}));
    CHECK(empty_rows.empty());

    const ember::Tensor two_by_zero(ember::Shape{2, 0});
    const ember::Tensor zero_columns = ember::ops::matmul(three_by_two, two_by_zero);
    CHECK(zero_columns.shape() == ember::Shape({3, 0}));
    CHECK(zero_columns.empty());
}

void rejects_non_matrix_operands() {
    const ember::Tensor vector(ember::Shape{2}, std::vector<float>{1, 2});
    const ember::Tensor matrix(ember::Shape{2, 2}, std::vector<float>{1, 2, 3, 4});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::matmul(vector, matrix); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::matmul(matrix, vector); });
}

void rejects_incompatible_inner_dimensions() {
    const ember::Tensor left(ember::Shape{2, 3});
    const ember::Tensor right(ember::Shape{4, 2});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::matmul(left, right); });
}



void reduces_all_elements_with_wide_accumulation() {
    const ember::Tensor input(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    check_near(ember::ops::reduce_sum(input), 10.0F);
    const ember::Tensor scalar(ember::Shape{}, std::vector<float>{-2.25F});
    check_near(ember::ops::reduce_sum(scalar), -2.25F);
}

void empty_tensor_sum_is_zero() {
    const ember::Tensor input(ember::Shape{0, 4});
    CHECK(ember::ops::reduce_sum(input) == 0.0F);
}

void softmax_normalizes_vector() {
    const ember::Tensor input(ember::Shape{3}, std::vector<float>{1.0F, 2.0F, 3.0F});
    const ember::Tensor result = ember::ops::softmax(input);
    CHECK(result.shape() == input.shape());
    check_near(result.at(0), 0.09003057F);
    check_near(result.at(1), 0.24472848F);
    check_near(result.at(2), 0.66524094F);
    check_near(ember::ops::reduce_sum(result), 1.0F);
}

void softmax_is_stable_for_large_logits() {
    const ember::Tensor input(ember::Shape{3}, std::vector<float>{10000.0F, 10001.0F, 10002.0F});
    const ember::Tensor result = ember::ops::softmax(input);
    check_near(result.at(0), 0.09003057F);
    check_near(result.at(1), 0.24472848F);
    check_near(result.at(2), 0.66524094F);
}

void softmax_handles_empty_vector() {
    const ember::Tensor input(ember::Shape{0});
    const ember::Tensor result = ember::ops::softmax(input);
    CHECK(result.shape() == input.shape());
    CHECK(result.empty());
}

void softmax_handles_infinities_explicitly() {
    const float infinity = std::numeric_limits<float>::infinity();
    const ember::Tensor input(ember::Shape{3}, std::vector<float>{infinity, 4.0F, infinity});
    const ember::Tensor result = ember::ops::softmax(input);
    check_near(result.at(0), 0.5F);
    CHECK(result.at(1) == 0.0F);
    check_near(result.at(2), 0.5F);

    const ember::Tensor negative_infinity(ember::Shape{2}, std::vector<float>{0.0F, -infinity});
    const ember::Tensor negative_result = ember::ops::softmax(negative_infinity);
    check_near(negative_result.at(0), 1.0F);
    CHECK(negative_result.at(1) == 0.0F);
}

void softmax_rejects_nan_and_all_negative_infinity() {
    const float infinity = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const ember::Tensor nan_input(ember::Shape{2}, std::vector<float>{1.0F, nan});
    const ember::Tensor negative_infinity_input(ember::Shape{2}, std::vector<float>{-infinity, -infinity});
    expect_throws<std::domain_error>([&] { (void)ember::ops::softmax(nan_input); });
    expect_throws<std::domain_error>([&] { (void)ember::ops::softmax(negative_infinity_input); });
}

void softmax_rejects_non_vector_inputs() {
    const ember::Tensor matrix(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::softmax(matrix); });
}


void activation_functions_match_reference_values() {
    const ember::Tensor input(ember::Shape{3}, std::vector<float>{-2.0F, 0.0F, 2.0F});
    const ember::Tensor relu = ember::ops::relu(input);
    const ember::Tensor silu = ember::ops::silu(input);
    const ember::Tensor gelu = ember::ops::gelu(input);
    CHECK(relu.shape() == input.shape());
    CHECK(silu.shape() == input.shape());
    CHECK(gelu.shape() == input.shape());
    check_near(relu.at(0), 0.0F);
    check_near(relu.at(1), 0.0F);
    check_near(relu.at(2), 2.0F);
    check_near(silu.at(0), -0.23840584F);
    check_near(silu.at(1), 0.0F);
    check_near(silu.at(2), 1.76159416F);
    check_near(gelu.at(0), -0.04550026F);
    check_near(gelu.at(1), 0.0F);
    check_near(gelu.at(2), 1.95449974F);
}

void activation_functions_handle_extreme_values() {
    const float infinity = std::numeric_limits<float>::infinity();
    const ember::Tensor input(ember::Shape{4}, std::vector<float>{-infinity, -1000.0F, 1000.0F, infinity});
    const ember::Tensor relu = ember::ops::relu(input);
    const ember::Tensor silu = ember::ops::silu(input);
    const ember::Tensor gelu = ember::ops::gelu(input);
    CHECK(relu.at(0) == 0.0F);
    CHECK(relu.at(1) == 0.0F);
    check_near(relu.at(2), 1000.0F);
    CHECK(std::isinf(relu.at(3)));
    CHECK(silu.at(0) == 0.0F);
    CHECK(silu.at(1) == 0.0F);
    check_near(silu.at(2), 1000.0F);
    CHECK(std::isinf(silu.at(3)));
    CHECK(gelu.at(0) == 0.0F);
    CHECK(gelu.at(1) == 0.0F);
    check_near(gelu.at(2), 1000.0F);
    CHECK(std::isinf(gelu.at(3)));
}

void activation_functions_propagate_nan() {
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const ember::Tensor input(ember::Shape{1}, std::vector<float>{nan});
    CHECK(std::isnan(ember::ops::relu(input).at(0)));
    CHECK(std::isnan(ember::ops::silu(input).at(0)));
    CHECK(std::isnan(ember::ops::gelu(input).at(0)));
}

void rms_norm_normalizes_vector() {
    const ember::Tensor input(ember::Shape{2}, std::vector<float>{3.0F, 4.0F});
    const ember::Tensor result = ember::ops::rms_norm(input, 1.0e-5F);
    CHECK(result.shape() == input.shape());
    check_near(result.at(0), 0.8485281F);
    check_near(result.at(1), 1.1313708F);
    const double mean_square = (static_cast<double>(result.at(0)) * result.at(0)
        + static_cast<double>(result.at(1)) * result.at(1)) / 2.0;
    CHECK(std::fabs(mean_square - 1.0) < 1.0e-5);
}

void rms_norm_applies_learned_weights() {
    const ember::Tensor input(ember::Shape{2}, std::vector<float>{3.0F, 4.0F});
    const ember::Tensor weights(ember::Shape{2}, std::vector<float>{2.0F, 0.5F});
    const ember::Tensor unweighted = ember::ops::rms_norm(input, 1.0e-5F);
    const ember::Tensor weighted = ember::ops::rms_norm(input, weights, 1.0e-5F);
    check_near(weighted.at(0), unweighted.at(0) * 2.0F);
    check_near(weighted.at(1), unweighted.at(1) * 0.5F);
}

void rms_norm_handles_empty_vectors() {
    const ember::Tensor input(ember::Shape{0});
    const ember::Tensor weights(ember::Shape{0});
    CHECK(ember::ops::rms_norm(input, 1.0e-5F).empty());
    CHECK(ember::ops::rms_norm(input, weights, 1.0e-5F).empty());
}

void rms_norm_rejects_invalid_shapes_epsilon_and_non_finite_values() {
    const ember::Tensor matrix(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor vector(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor wrong_weights(ember::Shape{1}, std::vector<float>{1.0F});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(matrix, 1.0e-5F); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(vector, wrong_weights, 1.0e-5F); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(vector, 0.0F); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(vector, -1.0F); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(vector, std::numeric_limits<float>::infinity()); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::rms_norm(vector, std::numeric_limits<float>::quiet_NaN()); });
    const ember::Tensor non_finite(ember::Shape{2}, std::vector<float>{1.0F, std::numeric_limits<float>::infinity()});
    expect_throws<std::domain_error>([&] { (void)ember::ops::rms_norm(non_finite, 1.0e-5F); });
}










void qwen2_model_forward_runs_embedding_decoder_and_tied_logits() {
    const auto layer_weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor embeddings(ember::Shape{3, 2},
        std::vector<float>{0.25F, -0.5F, 1.0F, 2.0F, -1.0F, 0.5F});
    const ember::Tensor final_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::architectures::qwen2::ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const ember::architectures::qwen2::ModelWeights weights{
        embeddings, {layer_weights}, final_norm, std::nullopt};
    const std::array<std::uint32_t, 2> ids{1, 2};
    const ember::Tensor actual = ember::architectures::qwen2::forward_logits(ids, config, weights);

    ember::Tensor expected = ember::ops::embedding_lookup(embeddings, ids);
    expected = ember::architectures::qwen2::decoder_layer(expected, config.decoder_layer, layer_weights);
    expected = ember::architectures::qwen2::project_logits(
        expected, final_norm, embeddings, config.decoder_layer.rms_norm_epsilon);
    CHECK(actual.shape() == ember::Shape({2, 3}));
    for (std::size_t i = 0; i < actual.size(); ++i) check_near(actual.at(i), expected.at(i));
}

void qwen2_model_forward_runs_multiple_decoder_layers_in_order() {
    const auto first_layer = make_identity_qwen2_decoder_weights();
    const auto second_layer = make_identity_qwen2_decoder_weights();
    const ember::Tensor embeddings(ember::Shape{2, 2},
        std::vector<float>{1.0F, 2.0F, 0.5F, -1.0F});
    const ember::Tensor final_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::Tensor untied_head(ember::Shape{2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::architectures::qwen2::ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 2};
    const ember::architectures::qwen2::ModelWeights weights{
        embeddings, {first_layer, second_layer}, final_norm, untied_head};
    const std::array<std::uint32_t, 1> ids{0};
    const ember::Tensor actual = ember::architectures::qwen2::forward_logits(ids, config, weights);

    ember::Tensor expected = ember::ops::embedding_lookup(embeddings, ids);
    expected = ember::architectures::qwen2::decoder_layer(expected, config.decoder_layer, first_layer);
    expected = ember::architectures::qwen2::decoder_layer(expected, config.decoder_layer, second_layer);
    expected = ember::architectures::qwen2::project_logits(
        expected, final_norm, untied_head, config.decoder_layer.rms_norm_epsilon);
    CHECK(actual.shape() == ember::Shape({1, 2}));
    check_near(actual.at(0), expected.at(0));
    check_near(actual.at(1), expected.at(1));
}

void qwen2_incremental_kv_cache_matches_full_prefill_logits() {
    const auto layer_weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor embeddings(ember::Shape{3, 2},
        std::vector<float>{0.25F, -0.5F, 1.0F, 2.0F, -1.0F, 0.5F});
    const ember::Tensor final_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::architectures::qwen2::ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const ember::architectures::qwen2::ModelWeights weights{
        embeddings, {layer_weights}, final_norm, std::nullopt};
    const std::array<std::uint32_t, 3> ids{1, 2, 0};
    const ember::Tensor prefill = ember::architectures::qwen2::forward_logits(ids, config, weights);

    ember::architectures::qwen2::KvCache cache;
    for (std::size_t position = 0; position < ids.size(); ++position) {
        const ember::Tensor step = ember::architectures::qwen2::forward_token_logits(
            ids[position], config, weights, cache);
        CHECK(step.shape() == ember::Shape({1, 3}));
        CHECK(cache.next_position == position + 1);
        CHECK(cache.layers.size() == 1);
        CHECK(cache.layers[0].keys->shape() == ember::Shape({position + 1, 1, 2}));
        CHECK(cache.layers[0].values->shape() == ember::Shape({position + 1, 1, 2}));
        for (std::size_t token = 0; token < 3; ++token) {
            check_near(step.at(token), prefill.at(position * 3 + token), 2.0e-5F);
        }
    }
    cache.clear();
    CHECK(cache.layers.empty());
    CHECK(cache.next_position == 0);
}

void qwen2_model_forward_supports_empty_sequences() {
    const auto layer_weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor embeddings(ember::Shape{3, 2});
    const ember::Tensor final_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::architectures::qwen2::ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const ember::architectures::qwen2::ModelWeights weights{
        embeddings, {layer_weights}, final_norm, std::nullopt};
    const std::array<std::uint32_t, 0> ids{};
    const ember::Tensor logits = ember::architectures::qwen2::forward_logits(ids, config, weights);
    CHECK(logits.shape() == ember::Shape({0, 3}));
    CHECK(logits.empty());
}

void qwen2_model_forward_rejects_invalid_ids_layers_and_shapes() {
    const auto layer_weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor embeddings(ember::Shape{3, 2},
        std::vector<float>{0.25F, -0.5F, 1.0F, 2.0F, -1.0F, 0.5F});
    const ember::Tensor final_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::architectures::qwen2::ModelConfig config{{2, 1, 1, 10000.0, 1.0e-6F}, 1};
    const ember::architectures::qwen2::ModelWeights weights{
        embeddings, {layer_weights}, final_norm, std::nullopt};
    const std::array<std::uint32_t, 1> bad_id{3};
    const std::array<std::uint32_t, 1> valid_id{0};
    expect_throws<std::out_of_range>([&] {
        (void)ember::architectures::qwen2::forward_logits(bad_id, config, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::forward_logits(
            valid_id, {{2, 1, 1, 10000.0, 1.0e-6F}, 2}, weights);
    });
    auto bad_output_head = weights;
    bad_output_head.lm_head_weight = ember::Tensor(ember::Shape{2, 2});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::forward_logits(valid_id, config, bad_output_head);
    });
    auto bad_norm = weights;
    bad_norm.final_norm_weight = ember::Tensor(ember::Shape{1});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::forward_logits(valid_id, config, bad_norm);
    });
    auto bad_layer = weights;
    bad_layer.decoder_layers[0].query_projection.weight = ember::Tensor(ember::Shape{1, 2});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::forward_logits(valid_id, config, bad_layer);
    });
}

void embedding_lookup_copies_requested_vocabulary_rows_in_order() {
    const ember::Tensor embeddings(ember::Shape{3, 2},
        std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
    const std::array<std::uint32_t, 3> ids{2, 0, 2};
    const ember::Tensor output = ember::ops::embedding_lookup(embeddings, ids);
    CHECK(output.shape() == ember::Shape({3, 2}));
    CHECK(output.values()[0] == 5.0F);
    CHECK(output.values()[1] == 6.0F);
    CHECK(output.values()[2] == 1.0F);
    CHECK(output.values()[3] == 2.0F);
    CHECK(output.values()[4] == 5.0F);
    CHECK(output.values()[5] == 6.0F);
    CHECK(embeddings.at(0) == 1.0F);
}

void embedding_lookup_supports_empty_sequences_and_single_tokens() {
    const ember::Tensor embeddings(ember::Shape{2, 3},
        std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
    const std::array<std::uint32_t, 0> empty_ids{};
    const ember::Tensor empty = ember::ops::embedding_lookup(embeddings, empty_ids);
    CHECK(empty.shape() == ember::Shape({0, 3}));
    CHECK(empty.empty());
    const std::array<std::uint32_t, 1> single_id{1};
    const ember::Tensor single = ember::ops::embedding_lookup(embeddings, single_id);
    CHECK(single.shape() == ember::Shape({1, 3}));
    CHECK(single.at(0) == 4.0F);
    CHECK(single.at(2) == 6.0F);
}

void embedding_lookup_rejects_invalid_matrices_and_token_ids() {
    const ember::Tensor valid(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const ember::Tensor rank_one(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor no_vocabulary(ember::Shape{0, 2});
    const ember::Tensor no_features(ember::Shape{2, 0});
    const std::array<std::uint32_t, 1> out_of_range{2};
    const std::array<std::uint32_t, 1> huge_id{std::numeric_limits<std::uint32_t>::max()};
    const std::array<std::uint32_t, 0> empty_ids{};
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::embedding_lookup(rank_one, empty_ids);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::embedding_lookup(no_vocabulary, empty_ids);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::embedding_lookup(no_features, empty_ids);
    });
    expect_throws<std::out_of_range>([&] {
        (void)ember::ops::embedding_lookup(valid, out_of_range);
    });
    expect_throws<std::out_of_range>([&] {
        (void)ember::ops::embedding_lookup(valid, huge_id);
    });
}

void qwen2_lm_head_applies_final_rms_norm_and_projects_vocabulary_logits() {
    const ember::Tensor hidden(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::Tensor output_weight(ember::Shape{3, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F});
    constexpr float epsilon = 1.0e-6F;
    const ember::Tensor logits = ember::architectures::qwen2::project_logits(
        hidden, norm, output_weight, epsilon);
    CHECK(logits.shape() == ember::Shape({1, 3}));
    const double inverse_rms = 1.0 / std::sqrt(2.5 + static_cast<double>(epsilon));
    check_near(logits.at(0), static_cast<float>(inverse_rms));
    check_near(logits.at(1), static_cast<float>(2.0 * inverse_rms));
    check_near(logits.at(2), static_cast<float>(3.0 * inverse_rms));
}

void qwen2_lm_head_supports_empty_sequences_and_tied_embeddings() {
    const ember::Tensor hidden(ember::Shape{0, 2});
    const ember::Tensor embedding_and_head(ember::Shape{3, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F});
    const ember::Tensor norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::Tensor logits = ember::architectures::qwen2::project_logits(
        hidden, norm, embedding_and_head, 1.0e-6F);
    CHECK(logits.shape() == ember::Shape({0, 3}));
    CHECK(logits.empty());
}

void qwen2_lm_head_rejects_incompatible_hidden_norm_and_projection_shapes() {
    const ember::Tensor hidden(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor rank_one(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor good_norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::Tensor wrong_norm(ember::Shape{1}, std::vector<float>{1.0F});
    const ember::Tensor wrong_head(ember::Shape{3, 1});
    const ember::Tensor no_vocab(ember::Shape{0, 2});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::project_logits(rank_one, good_norm, wrong_head, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::project_logits(hidden, wrong_norm, wrong_head, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::project_logits(hidden, good_norm, wrong_head, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::project_logits(hidden, good_norm, no_vocab, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::project_logits(hidden, good_norm,
            ember::Tensor(ember::Shape{2, 2}), 0.0F);
    });
}

ember::architectures::qwen2::DecoderLayerWeights make_identity_qwen2_decoder_weights() {
    const ember::Tensor identity(ember::Shape{2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor norm(ember::Shape{2}, std::vector<float>{1.0F, 1.0F});
    const ember::architectures::qwen2::ProjectionWeights projection{identity, std::nullopt};
    return ember::architectures::qwen2::DecoderLayerWeights{
        norm,
        projection,
        projection,
        projection,
        projection,
        norm,
        ember::architectures::qwen2::MlpWeights{identity, identity, identity, std::nullopt, std::nullopt, std::nullopt}
    };
}

void qwen2_decoder_layer_matches_single_token_reference() {
    const ember::architectures::qwen2::DecoderLayerConfig config{
        2, 1, 1, 10000.0, 1.0e-6F};
    const auto weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor input(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor output = ember::architectures::qwen2::decoder_layer(input, config, weights);
    CHECK(output.shape() == input.shape());

    const double epsilon = static_cast<double>(config.rms_norm_epsilon);
    const double initial_scale = 1.0 / std::sqrt(2.5 + epsilon);
    const double residual_zero = 1.0 + initial_scale;
    const double residual_one = 2.0 + 2.0 * initial_scale;
    const double post_mean_square =
        (residual_zero * residual_zero + residual_one * residual_one) / 2.0;
    const double post_scale = 1.0 / std::sqrt(post_mean_square + epsilon);
    const double normalized_zero = residual_zero * post_scale;
    const double normalized_one = residual_one * post_scale;
    const double expected_zero = residual_zero
        + normalized_zero * normalized_zero / (1.0 + std::exp(-normalized_zero));
    const double expected_one = residual_one
        + normalized_one * normalized_one / (1.0 + std::exp(-normalized_one));
    check_near(output.at(0), static_cast<float>(expected_zero));
    check_near(output.at(1), static_cast<float>(expected_one));
}

void qwen2_decoder_layer_matches_independent_golden_output() {
    // Golden values computed with an independent float64 NumPy reference
    // (tests/reference/qwen2_numpy_reference.py) from the decimal weights
    // below: 2 query heads share 1 KV head, every projection has a bias,
    // RoPE theta=10000 over 3 positions, distinct gate/up/down weights.
    // The identity-weight tests cannot catch GQA grouping, RoPE pairing,
    // bias, or gate/up wiring errors; these values can.
    using namespace ember::architectures::qwen2;
    const auto vec4 = [](std::vector<float> values) {
        const std::size_t size = values.size();
        return ember::Tensor(ember::Shape{size}, std::move(values));
    };
    const ProjectionWeights query_p{
        ember::Tensor(ember::Shape{4, 4}, {-0.227F, -0.496F, 0.03F, 0.67F, -0.246F, -0.31F,
            0.245F, 0.178F, 0.053F, -0.465F, -0.015F, 0.348F, -0.672F, -0.229F, -0.951F, -0.645F}),
        vec4({-0.921F, -0.118F, -0.634F, 0.136F})};
    const ProjectionWeights key_p{
        ember::Tensor(ember::Shape{2, 4},
            {0.078F, -0.093F, -1.258F, -0.269F, -0.024F, 0.057F, -0.765F, -0.239F}),
        vec4({-0.489F, -0.404F})};
    const ProjectionWeights value_p{
        ember::Tensor(ember::Shape{2, 4},
            {0.53F, -0.404F, -0.016F, 0.442F, -0.292F, -0.056F, 0.055F, 0.032F}),
        vec4({-0.613F, 0.038F})};
    const ProjectionWeights output_p{
        ember::Tensor(ember::Shape{4, 4}, {0.679F, -0.774F, 0.43F, 0.06F, -0.321F, 1.0F,
            0.381F, -0.6F, 0.037F, 0.288F, -0.094F, 0.341F, -0.033F, 0.334F, 0.719F, -0.338F}),
        vec4({0.102F, -0.232F, 0.064F, -0.594F})};
    const MlpWeights mlp_weights{
        ember::Tensor(ember::Shape{3, 4}, {-0.662F, -0.397F, 0.323F, -0.996F, -0.232F,
            -0.049F, 0.629F, 0.345F, -0.164F, -0.184F, -0.125F, 0.762F}),
        ember::Tensor(ember::Shape{3, 4}, {-0.06F, -0.099F, -0.557F, -0.006F, -0.222F,
            0.583F, 0.327F, -0.012F, 0.334F, -0.17F, 0.526F, -0.003F}),
        ember::Tensor(ember::Shape{4, 3}, {-0.844F, -1.018F, -0.152F, -0.45F, 0.082F,
            1.122F, -0.416F, -0.312F, 0.103F, 0.247F, -0.088F, -0.103F}),
        vec4({-0.214F, -0.152F, 0.176F}),
        vec4({0.292F, -0.645F, 0.173F}),
        vec4({0.351F, 0.26F, -0.517F, -0.04F})};
    const DecoderLayerWeights weights{
        vec4({1.0F, 1.06F, 0.945F, 0.822F}),
        query_p, key_p, value_p, output_p,
        vec4({0.884F, 0.961F, 1.18F, 1.229F}),
        mlp_weights};
    const DecoderLayerConfig config{4, 2, 1, 10000.0, 1.0e-6F};

    const ember::Tensor input(ember::Shape{3, 4},
        {0.035F, -1.054F, 0.26F, -0.858F, 0.972F, 0.193F,
         0.089F, -0.591F, -0.119F, -1.998F, -1.131F, 0.363F});
    const std::array<float, 12> expected{
        -0.53203066F, -1.33943347F, -0.35283488F, -1.65635503F,
         0.76920415F, -0.08621179F, -0.63908552F, -1.37719888F,
        -0.56444598F, -2.17770452F, -1.90464458F, -0.34860006F};

    const ember::Tensor output = decoder_layer(input, config, weights);
    CHECK(output.shape() == ember::Shape({3, 4}));
    for (std::size_t index = 0; index < expected.size(); ++index) {
        check_near(output.at(index), expected[index], 2.0e-5F);
    }

    // The incremental KV-cached step must reproduce the same golden rows,
    // one position at a time (exercises RoPE position offsets and cache
    // append against the same reference values, not just self-consistency).
    LayerKvCache cache;
    for (std::size_t position = 0; position < 3; ++position) {
        const ember::Tensor token(ember::Shape{1, 4},
            std::vector<float>(input.values().begin() + static_cast<std::ptrdiff_t>(position * 4),
                input.values().begin() + static_cast<std::ptrdiff_t>((position + 1) * 4)));
        auto [step_output, next_cache] =
            decoder_layer_step(token, config, weights, cache, position);
        cache = std::move(next_cache);
        CHECK(step_output.shape() == ember::Shape({1, 4}));
        for (std::size_t column = 0; column < 4; ++column) {
            check_near(step_output.at(column), expected[position * 4 + column], 2.0e-5F);
        }
    }
}

void qwen2_decoder_layer_does_not_leak_future_tokens() {
    const ember::architectures::qwen2::DecoderLayerConfig config{
        2, 1, 1, 10000.0, 1.0e-6F};
    const auto weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor first(ember::Shape{2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor changed_future(ember::Shape{2, 2},
        std::vector<float>{1.0F, 0.0F, 8.0F, -3.0F});
    const ember::Tensor first_output =
        ember::architectures::qwen2::decoder_layer(first, config, weights);
    const ember::Tensor changed_output =
        ember::architectures::qwen2::decoder_layer(changed_future, config, weights);
    check_near(first_output.at(0), changed_output.at(0));
    check_near(first_output.at(1), changed_output.at(1));
    CHECK(std::fabs(first_output.at(2) - changed_output.at(2)) > 1.0e-4F
        || std::fabs(first_output.at(3) - changed_output.at(3)) > 1.0e-4F);
}

void qwen2_decoder_layer_preserves_empty_sequences() {
    const ember::architectures::qwen2::DecoderLayerConfig config{
        2, 1, 1, 10000.0, 1.0e-6F};
    const auto weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor input(ember::Shape{0, 2});
    const ember::Tensor output = ember::architectures::qwen2::decoder_layer(input, config, weights);
    CHECK(output.shape() == input.shape());
    CHECK(output.empty());
}

void qwen2_decoder_layer_rejects_incompatible_configs_and_weights() {
    const auto weights = make_identity_qwen2_decoder_weights();
    const ember::Tensor input(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::architectures::qwen2::DecoderLayerConfig odd_head_dim{
        2, 2, 1, 10000.0, 1.0e-6F};
    const ember::architectures::qwen2::DecoderLayerConfig invalid_query_divisibility{
        2, 3, 1, 10000.0, 1.0e-6F};
    const ember::architectures::qwen2::DecoderLayerConfig invalid_kv_grouping{
        2, 1, 2, 10000.0, 1.0e-6F};
    const ember::architectures::qwen2::DecoderLayerConfig invalid_theta{
        2, 1, 1, 0.0, 1.0e-6F};
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, odd_head_dim, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, invalid_query_divisibility, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, invalid_kv_grouping, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, invalid_theta, weights);
    });
    auto wrong_projection = weights;
    wrong_projection.query_projection.weight = ember::Tensor(ember::Shape{1, 2});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, {2, 1, 1, 10000.0, 1.0e-6F}, wrong_projection);
    });
    auto wrong_norm = weights;
    wrong_norm.input_layer_norm_weight = ember::Tensor(ember::Shape{1}, std::vector<float>{1.0F});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::architectures::qwen2::decoder_layer(input, {2, 1, 1, 10000.0, 1.0e-6F}, wrong_norm);
    });
}

void qwen2_mlp_composes_gate_up_swiglu_and_down_projections() {
    const ember::Tensor input(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor identity(ember::Shape{2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::architectures::qwen2::MlpWeights weights{identity, identity, identity, std::nullopt, std::nullopt, std::nullopt};
    const ember::Tensor output = ember::architectures::qwen2::mlp(input, weights);
    CHECK(output.shape() == input.shape());
    check_near(output.at(0), static_cast<float>(1.0 / (1.0 + std::exp(-1.0))));
    check_near(output.at(1), static_cast<float>(4.0 / (1.0 + std::exp(-2.0))));
}

void qwen2_mlp_supports_projection_biases() {
    const ember::Tensor input(ember::Shape{1, 1}, std::vector<float>{1.0F});
    const ember::architectures::qwen2::MlpWeights weights{
        ember::Tensor(ember::Shape{1, 1}, std::vector<float>{1.0F}),
        ember::Tensor(ember::Shape{1, 1}, std::vector<float>{2.0F}),
        ember::Tensor(ember::Shape{1, 1}, std::vector<float>{3.0F}),
        ember::Tensor(ember::Shape{1}, std::vector<float>{0.5F}),
        ember::Tensor(ember::Shape{1}, std::vector<float>{-0.5F}),
        ember::Tensor(ember::Shape{1}, std::vector<float>{1.0F})};
    const ember::Tensor output = ember::architectures::qwen2::mlp(input, weights);
    const double activated = (1.5 * 1.5) / (1.0 + std::exp(-1.5));
    check_near(output.at(0), static_cast<float>(1.0 + 3.0 * activated));
}

void qwen2_mlp_supports_empty_sequence_batches() {
    const ember::Tensor input(ember::Shape{0, 2});
    const ember::Tensor gate(ember::Shape{3, 2});
    const ember::Tensor up(ember::Shape{3, 2});
    const ember::Tensor down(ember::Shape{2, 3});
    const ember::architectures::qwen2::MlpWeights weights{gate, up, down, std::nullopt, std::nullopt, std::nullopt};
    const ember::Tensor output = ember::architectures::qwen2::mlp(input, weights);
    CHECK(output.shape() == input.shape());
    CHECK(output.empty());
}

void qwen2_mlp_rejects_incompatible_weights_and_biases() {
    const ember::Tensor input(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor gate(ember::Shape{3, 2});
    const ember::Tensor up_wrong(ember::Shape{2, 2});
    const ember::Tensor down(ember::Shape{2, 3});
    const ember::Tensor down_wrong(ember::Shape{1, 3});
    const ember::Tensor identity_gate(ember::Shape{3, 2});
    const ember::Tensor identity_up(ember::Shape{3, 2});
    const ember::Tensor bad_bias(ember::Shape{1, 3});
    const ember::Tensor rank_one_input(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    expect_throws<std::invalid_argument>([&] {
        const ember::architectures::qwen2::MlpWeights weights{gate, up_wrong, down, std::nullopt, std::nullopt, std::nullopt};
        (void)ember::architectures::qwen2::mlp(input, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        const ember::architectures::qwen2::MlpWeights weights{identity_gate, identity_up, down_wrong, std::nullopt, std::nullopt, std::nullopt};
        (void)ember::architectures::qwen2::mlp(input, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        const ember::architectures::qwen2::MlpWeights weights{
            identity_gate, identity_up, down, bad_bias, std::nullopt, std::nullopt};
        (void)ember::architectures::qwen2::mlp(input, weights);
    });
    expect_throws<std::invalid_argument>([&] {
        const ember::architectures::qwen2::MlpWeights weights{gate, gate, down, std::nullopt, std::nullopt, std::nullopt};
        (void)ember::architectures::qwen2::mlp(rank_one_input, weights);
    });
}

void linear_projects_rows_with_output_by_input_weights_and_bias() {
    const ember::Tensor input(ember::Shape{2, 3},
        std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F, 6.0F});
    const ember::Tensor weights(ember::Shape{2, 3},
        std::vector<float>{1.0F, 0.0F, -1.0F, 0.5F, 0.5F, 0.5F});
    const ember::Tensor bias(ember::Shape{2}, std::vector<float>{1.0F, -1.0F});
    const ember::Tensor output = ember::ops::linear(input, weights, bias);
    CHECK(output.shape() == ember::Shape({2, 2}));
    check_near(output.at(0), -1.0F);
    check_near(output.at(1), 2.0F);
    check_near(output.at(2), -1.0F);
    check_near(output.at(3), 6.5F);
    CHECK(input.at(0) == 1.0F);
    CHECK(weights.at(0) == 1.0F);
}

void linear_supports_no_bias_and_empty_inner_dimensions() {
    const ember::Tensor input(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const ember::Tensor weights(ember::Shape{1, 2}, std::vector<float>{2.0F, -1.0F});
    const ember::Tensor output = ember::ops::linear(input, weights);
    check_near(output.at(0), 0.0F);
    check_near(output.at(1), 2.0F);

    const ember::Tensor empty_features(ember::Shape{2, 0});
    const ember::Tensor empty_weights(ember::Shape{3, 0});
    const ember::Tensor empty_input_output = ember::ops::linear(empty_features, empty_weights);
    CHECK(empty_input_output.shape() == ember::Shape({2, 3}));
    for (const float value : empty_input_output.values()) CHECK(value == 0.0F);
    const ember::Tensor bias(ember::Shape{3}, std::vector<float>{1.0F, -2.0F, 3.0F});
    const ember::Tensor bias_only = ember::ops::linear(empty_features, empty_weights, bias);
    for (std::size_t row = 0; row < 2; ++row) {
        check_near(bias_only.at(row * 3), 1.0F);
        check_near(bias_only.at(row * 3 + 1), -2.0F);
        check_near(bias_only.at(row * 3 + 2), 3.0F);
    }
}

void linear_rejects_invalid_ranks_dimensions_and_bias() {
    const ember::Tensor input(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const ember::Tensor valid_weights(ember::Shape{3, 2}, std::vector<float>{1, 0, 0, 1, 1, 1});
    const ember::Tensor rank_one(ember::Shape{2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor rank_three(ember::Shape{1, 2, 2}, std::vector<float>{1, 0, 0, 1});
    const ember::Tensor wrong_inner(ember::Shape{3, 1}, std::vector<float>{1, 2, 3});
    const ember::Tensor wrong_bias_rank(ember::Shape{1, 3}, std::vector<float>{1, 2, 3});
    const ember::Tensor wrong_bias_size(ember::Shape{2}, std::vector<float>{1, 2});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::linear(rank_one, valid_weights); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::linear(input, rank_three); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::linear(input, wrong_inner); });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::linear(input, valid_weights, wrong_bias_rank);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::linear(input, valid_weights, wrong_bias_size);
    });
}

void swiglu_applies_silu_gate_times_up() {
    const ember::Tensor gate(ember::Shape{3}, std::vector<float>{-1.0F, 0.0F, 1.0F});
    const ember::Tensor up(ember::Shape{3}, std::vector<float>{2.0F, -3.0F, 4.0F});
    const ember::Tensor output = ember::ops::swiglu(gate, up);
    check_near(output.at(0), static_cast<float>((-1.0 / (1.0 + std::exp(1.0))) * 2.0));
    check_near(output.at(1), 0.0F);
    check_near(output.at(2), static_cast<float>((1.0 / (1.0 + std::exp(-1.0))) * 4.0));
}

void swiglu_supports_matrix_and_empty_activations_and_rejects_mismatches() {
    const ember::Tensor gate(ember::Shape{2, 2}, std::vector<float>{0.0F, 1.0F, -1.0F, 2.0F});
    const ember::Tensor up(ember::Shape{2, 2}, std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F});
    const ember::Tensor output = ember::ops::swiglu(gate, up);
    CHECK(output.shape() == gate.shape());
    const ember::Tensor empty_gate(ember::Shape{0, 4});
    const ember::Tensor empty_up(ember::Shape{0, 4});
    CHECK(ember::ops::swiglu(empty_gate, empty_up).empty());
    const ember::Tensor wrong_shape(ember::Shape{4}, std::vector<float>{1, 2, 3, 4});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::swiglu(gate, wrong_shape); });
}

void causal_attention_masks_future_keys() {
    const ember::Tensor queries(ember::Shape{2, 1, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor keys(ember::Shape{2, 1, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor values(ember::Shape{2, 1, 2},
        std::vector<float>{10.0F, 0.0F, 0.0F, 20.0F});
    const ember::Tensor output = ember::ops::causal_attention(queries, keys, values);
    CHECK(output.shape() == queries.shape());
    check_near(output.at(0), 10.0F);
    check_near(output.at(1), 0.0F);
    const double later_weight = 1.0 / (1.0 + std::exp(-1.0 / std::sqrt(2.0)));
    check_near(output.at(2), static_cast<float>(10.0 * (1.0 - later_weight)));
    check_near(output.at(3), static_cast<float>(20.0 * later_weight));
}

void grouped_query_attention_maps_query_heads_to_shared_kv_heads() {
    const ember::Tensor queries(ember::Shape{1, 4, 2},
        std::vector<float>{1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 0.0F});
    const ember::Tensor keys(ember::Shape{1, 2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor values(ember::Shape{1, 2, 2},
        std::vector<float>{10.0F, 0.0F, 0.0F, 20.0F});
    const ember::Tensor output = ember::ops::causal_attention(queries, keys, values);
    CHECK(output.shape() == queries.shape());
    for (std::size_t head = 0; head < 2; ++head) {
        check_near(output.at(head * 2), 10.0F);
        check_near(output.at(head * 2 + 1), 0.0F);
    }
    for (std::size_t head = 2; head < 4; ++head) {
        check_near(output.at(head * 2), 0.0F);
        check_near(output.at(head * 2 + 1), 20.0F);
    }
}

void causal_attention_supports_incremental_position_offsets() {
    const ember::Tensor queries(ember::Shape{1, 1, 2},
        std::vector<float>{0.0F, 1.0F});
    const ember::Tensor keys(ember::Shape{2, 1, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor values(ember::Shape{2, 1, 2},
        std::vector<float>{10.0F, 0.0F, 0.0F, 20.0F});
    const ember::Tensor output = ember::ops::causal_attention(queries, keys, values, 1);
    const double later_weight = 1.0 / (1.0 + std::exp(-1.0 / std::sqrt(2.0)));
    check_near(output.at(0), static_cast<float>(10.0 * (1.0 - later_weight)));
    check_near(output.at(1), static_cast<float>(20.0 * later_weight));
}

void causal_attention_preserves_empty_query_sequences() {
    const ember::Tensor queries(ember::Shape{0, 2, 4});
    const ember::Tensor keys(ember::Shape{0, 1, 4});
    const ember::Tensor values(ember::Shape{0, 1, 4});
    const ember::Tensor output = ember::ops::causal_attention(queries, keys, values);
    CHECK(output.shape() == queries.shape());
    CHECK(output.empty());
}

void causal_attention_rejects_invalid_shapes_heads_positions_and_values() {
    const ember::Tensor valid_queries(ember::Shape{1, 2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor valid_keys(ember::Shape{1, 1, 2},
        std::vector<float>{1.0F, 0.0F});
    const ember::Tensor valid_values(ember::Shape{1, 1, 2},
        std::vector<float>{2.0F, 3.0F});
    const ember::Tensor invalid_rank(ember::Shape{1, 2}, std::vector<float>{1.0F, 0.0F});
    const ember::Tensor invalid_query_heads(ember::Shape{1, 3, 2},
        std::vector<float>{1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 0.0F});
    const ember::Tensor two_kv_heads(ember::Shape{1, 2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor wrong_dim_keys(ember::Shape{1, 1, 4},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor wrong_dim_values(ember::Shape{1, 1, 4},
        std::vector<float>{2.0F, 3.0F, 4.0F, 5.0F});
    const ember::Tensor wrong_value_shape(ember::Shape{1, 1, 1},
        std::vector<float>{1.0F});
    const ember::Tensor short_keys(ember::Shape{1, 1, 2},
        std::vector<float>{1.0F, 0.0F});
    const ember::Tensor two_queries(ember::Shape{2, 2, 2},
        std::vector<float>{1, 0, 0, 1, 1, 0, 0, 1});
    const ember::Tensor non_finite_query(ember::Shape{1, 2, 2},
        std::vector<float>{1.0F, std::numeric_limits<float>::quiet_NaN(), 0.0F, 1.0F});
    const ember::Tensor non_finite_key(ember::Shape{1, 1, 2},
        std::vector<float>{std::numeric_limits<float>::infinity(), 0.0F});

    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::causal_attention(invalid_rank, valid_keys, valid_values);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::causal_attention(invalid_query_heads, two_kv_heads, two_kv_heads);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::causal_attention(valid_queries, wrong_dim_keys, wrong_dim_values);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::causal_attention(valid_queries, valid_keys, wrong_value_shape);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::causal_attention(two_queries, short_keys, valid_values);
    });
    expect_throws<std::overflow_error>([&] {
        (void)ember::ops::causal_attention(
            valid_queries, valid_keys, valid_values, std::numeric_limits<std::size_t>::max());
    });
    expect_throws<std::domain_error>([&] {
        (void)ember::ops::causal_attention(non_finite_query, valid_keys, valid_values);
    });
    expect_throws<std::domain_error>([&] {
        (void)ember::ops::causal_attention(valid_queries, non_finite_key, valid_values);
    });
}

void rope_rotates_split_half_pairs_at_the_requested_position() {
    const ember::Tensor input(ember::Shape{1, 1, 4},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor output = ember::ops::apply_rope(input, 10000.0, 1);
    check_near(output.at(0), static_cast<float>(std::cos(1.0)));
    check_near(output.at(1), static_cast<float>(-std::sin(0.01)));
    check_near(output.at(2), static_cast<float>(std::sin(1.0)));
    check_near(output.at(3), static_cast<float>(std::cos(0.01)));
}
void rope_rotates_attention_heads_independently() {
    const ember::Tensor input(ember::Shape{1, 2, 2},
        std::vector<float>{1.0F, 0.0F, 0.0F, 1.0F});
    const ember::Tensor output = ember::ops::apply_rope(input, 10000.0, 1);
    check_near(output.at(0), static_cast<float>(std::cos(1.0)));
    check_near(output.at(1), static_cast<float>(std::sin(1.0)));
    check_near(output.at(2), static_cast<float>(-std::sin(1.0)));
    check_near(output.at(3), static_cast<float>(std::cos(1.0)));
}
void rope_uses_absolute_position_offset_without_mutating_input() {
    const ember::Tensor input(ember::Shape{2, 1, 2},
        std::vector<float>{1.0F, 0.0F, 1.0F, 0.0F});
    const ember::Tensor output = ember::ops::apply_rope(input, 10000.0, 2);
    check_near(output.at(0), static_cast<float>(std::cos(2.0)));
    check_near(output.at(1), static_cast<float>(std::sin(2.0)));
    check_near(output.at(2), static_cast<float>(std::cos(3.0)));
    check_near(output.at(3), static_cast<float>(std::sin(3.0)));
    CHECK(input.values()[0] == 1.0F);
    CHECK(input.values()[1] == 0.0F);
    CHECK(input.values()[2] == 1.0F);
    CHECK(input.values()[3] == 0.0F);
}
void rope_preserves_empty_sequence_shape() {
    const ember::Tensor input(ember::Shape{0, 2, 4});
    const ember::Tensor output = ember::ops::apply_rope(input, 1000000.0);
    CHECK(output.shape() == input.shape());
    CHECK(output.empty());
}
void rope_rejects_invalid_shapes_parameters_and_position_overflow() {
    const ember::Tensor rank_two(ember::Shape{1, 2}, std::vector<float>{1.0F, 0.0F});
    const ember::Tensor odd_head(ember::Shape{1, 1, 3}, std::vector<float>{1.0F, 0.0F, 0.0F});
    const ember::Tensor zero_head(ember::Shape{1, 1, 0});
    const ember::Tensor valid(ember::Shape{2, 1, 2}, std::vector<float>{1.0F, 0.0F, 1.0F, 0.0F});
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::apply_rope(rank_two, 10000.0); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::apply_rope(odd_head, 10000.0); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::apply_rope(zero_head, 10000.0); });
    expect_throws<std::invalid_argument>([&] { (void)ember::ops::apply_rope(valid, 0.0); });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::apply_rope(valid, std::numeric_limits<double>::quiet_NaN());
    });
    expect_throws<std::overflow_error>([&] {
        (void)ember::ops::apply_rope(valid, 10000.0, std::numeric_limits<std::size_t>::max());
    });
}

void rms_norm_last_dim_normalizes_each_matrix_row() {
    const ember::Tensor input(ember::Shape{2, 2}, std::vector<float>{3.0F, 4.0F, 0.0F, 2.0F});
    const ember::Tensor result = ember::ops::rms_norm_last_dim(input, 1.0e-6F);
    CHECK(result.shape() == input.shape());
    check_near(result.at(0), 0.8485281F);
    check_near(result.at(1), 1.1313708F);
    check_near(result.at(2), 0.0F);
    check_near(result.at(3), 1.4142132F);
}

void rms_norm_last_dim_applies_shared_weights() {
    const ember::Tensor input(ember::Shape{2, 2}, std::vector<float>{1.0F, 0.0F, 0.0F, 2.0F});
    const ember::Tensor weight(ember::Shape{2}, std::vector<float>{2.0F, 3.0F});
    const ember::Tensor result = ember::ops::rms_norm_last_dim(input, weight, 1.0e-6F);
    check_near(result.at(0), 2.0F / std::sqrt(0.5F + 1.0e-6F));
    check_near(result.at(1), 0.0F);
    check_near(result.at(2), 0.0F);
    check_near(result.at(3), 6.0F / std::sqrt(2.0F + 1.0e-6F));
}

void rms_norm_last_dim_supports_higher_rank_and_empty_batches() {
    const ember::Tensor input(ember::Shape{2, 2, 2},
        std::vector<float>{3.0F, 4.0F, 0.0F, 2.0F, 5.0F, 12.0F, 8.0F, 15.0F});
    const ember::Tensor result = ember::ops::rms_norm_last_dim(input, 1.0e-6F);
    CHECK(result.shape() == input.shape());
    check_near(result.at(0), 0.8485281F);
    check_near(result.at(1), 1.1313708F);
    check_near(result.at(2), 0.0F);
    check_near(result.at(3), 1.4142132F);
    const float third_row_rms = std::sqrt(84.5F + 1.0e-6F);
    check_near(result.at(4), 5.0F / third_row_rms);
    check_near(result.at(5), 12.0F / third_row_rms);
    const float fourth_row_rms = std::sqrt(144.5F + 1.0e-6F);
    check_near(result.at(6), 8.0F / fourth_row_rms);
    check_near(result.at(7), 15.0F / fourth_row_rms);
    const ember::Tensor empty_batch(ember::Shape{0, 2});
    CHECK(ember::ops::rms_norm_last_dim(empty_batch, 1.0e-6F).empty());
}

void rms_norm_last_dim_rejects_invalid_inputs() {
    const ember::Tensor scalar(ember::Shape{}, std::vector<float>{1.0F});
    const ember::Tensor matrix(ember::Shape{1, 2}, std::vector<float>{1.0F, 2.0F});
    const ember::Tensor wrong_weight(ember::Shape{2, 1}, std::vector<float>{1.0F, 1.0F});
    const ember::Tensor non_finite_weight(
        ember::Shape{2}, std::vector<float>{1.0F, std::numeric_limits<float>::quiet_NaN()});
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::rms_norm_last_dim(scalar, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::rms_norm_last_dim(matrix, wrong_weight, 1.0e-6F);
    });
    expect_throws<std::invalid_argument>([&] {
        (void)ember::ops::rms_norm_last_dim(matrix, 0.0F);
    });
    expect_throws<std::domain_error>([&] {
        (void)ember::ops::rms_norm_last_dim(matrix, non_finite_weight, 1.0e-6F);
    });
    const ember::Tensor non_finite_input(
        ember::Shape{1, 2}, std::vector<float>{1.0F, std::numeric_limits<float>::infinity()});
    expect_throws<std::domain_error>([&] {
        (void)ember::ops::rms_norm_last_dim(non_finite_input, 1.0e-6F);
    });
}

void graph_composes_elementwise_and_softmax_operators() {
    ember::graph::Graph graph;
    const auto input = graph.input("tokens", ember::Shape{3});
    const auto bias = graph.constant(ember::Tensor(ember::Shape{3}, std::vector<float>{2.0F, 1.0F, 1.0F}));
    const auto shifted = graph.add(input, bias);
    const auto activated = graph.relu(shifted);
    const auto probabilities = graph.softmax(activated);
    const auto total = graph.reduce_sum(probabilities);
    graph.set_outputs({probabilities, total});

    const ember::graph::InputMap feeds{{"tokens", ember::Tensor(ember::Shape{3}, std::vector<float>{1.0F, 2.0F, 3.0F})}};
    const auto outputs = ember::graph::Executor{}.run(graph, feeds);
    CHECK(outputs.size() == 2);
    CHECK(outputs[0].shape() == ember::Shape({3}));
    check_near(ember::ops::reduce_sum(outputs[0]), 1.0F);
    CHECK(outputs[1].rank() == 0);
    check_near(outputs[1].at(0), 1.0F);
}

void graph_executes_matrix_multiplication() {
    ember::graph::Graph graph;
    const auto left = graph.input("left", ember::Shape{2, 3});
    const auto right = graph.constant(ember::Tensor(
        ember::Shape{3, 2}, std::vector<float>{7, 8, 9, 10, 11, 12}));
    const auto product = graph.matmul(left, right);
    graph.set_outputs({product});
    const ember::graph::InputMap feeds{{"left", ember::Tensor(
        ember::Shape{2, 3}, std::vector<float>{1, 2, 3, 4, 5, 6})}};
    const auto outputs = ember::graph::Executor{}.run(graph, feeds);
    CHECK(outputs.size() == 1);
    CHECK(outputs[0].shape() == ember::Shape({2, 2}));
    check_near(outputs[0].at(0), 58.0F);
    check_near(outputs[0].at(1), 64.0F);
    check_near(outputs[0].at(2), 139.0F);
    check_near(outputs[0].at(3), 154.0F);
}

void graph_executes_weighted_rms_norm() {
    ember::graph::Graph graph;
    const auto input = graph.input("hidden", ember::Shape{2});
    const auto weights = graph.constant(ember::Tensor(ember::Shape{2}, std::vector<float>{2.0F, 0.5F}));
    const auto normalized = graph.rms_norm(input, weights, 1.0e-5F);
    graph.set_outputs({normalized});
    const ember::graph::InputMap feeds{{"hidden", ember::Tensor(ember::Shape{2}, std::vector<float>{3.0F, 4.0F})}};
    const auto outputs = ember::graph::Executor{}.run(graph, feeds);
    CHECK(outputs.size() == 1);
    check_near(outputs[0].at(0), 1.6970562F);
    check_near(outputs[0].at(1), 0.5656854F);
}

void graph_rejects_missing_wrong_and_unexpected_inputs() {
    ember::graph::Graph graph;
    const auto input = graph.input("values", ember::Shape{2});
    graph.set_outputs({input});
    const ember::graph::Executor executor;
    expect_throws<std::invalid_argument>([&] { (void)executor.run(graph, {}); });
    const ember::graph::InputMap wrong_shape{{"values", ember::Tensor(ember::Shape{1}, std::vector<float>{1.0F})}};
    expect_throws<std::invalid_argument>([&] { (void)executor.run(graph, wrong_shape); });
    const ember::graph::InputMap extra{{"values", ember::Tensor(ember::Shape{2})}, {"unused", ember::Tensor(ember::Shape{1})}};
    expect_throws<std::invalid_argument>([&] { (void)executor.run(graph, extra); });
}

void graph_builder_rejects_invalid_references_and_duplicate_names() {
    ember::graph::Graph graph;
    expect_throws<std::out_of_range>([&] { (void)graph.relu(0); });
    (void)graph.input("x", ember::Shape{1});
    expect_throws<std::invalid_argument>([&] { (void)graph.input("x", ember::Shape{1}); });
    expect_throws<std::invalid_argument>([&] { (void)graph.input("", ember::Shape{1}); });
    expect_throws<std::out_of_range>([&] { graph.set_outputs({9}); });
}

void graph_requires_at_least_one_output() {
    ember::graph::Graph graph;
    (void)graph.input("x", ember::Shape{1});
    expect_throws<std::invalid_argument>([&] { graph.set_outputs({}); });
    const ember::graph::InputMap feeds{{"x", ember::Tensor(ember::Shape{1})}};
    expect_throws<std::logic_error>([&] { (void)ember::graph::Executor{}.run(graph, feeds); });
}


void gguf_parser_reads_header_metadata_arrays_and_f32_tensor() {
    const auto bytes = make_gguf_fixture();
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.version == 3);
    CHECK(file.alignment == 32);
    CHECK(file.tensor_count == 1);
    CHECK(file.metadata_count == 3);
    CHECK(file.data_start % 32 == 0);
    CHECK(std::get<std::uint32_t>(file.metadata.at("general.alignment")) == 32);
    CHECK(std::get<std::string>(file.metadata.at("general.architecture")) == "llama");
    const auto& tokens = std::get<ember::formats::GgufMetadataArray>(
        file.metadata.at("tokenizer.ggml.tokens"));
    CHECK(tokens.element_type == ember::formats::GgufMetadataType::String);
    CHECK(tokens.values.size() == 2);
    CHECK(std::get<std::string>(tokens.values[0]) == "alpha");
    CHECK(std::get<std::string>(tokens.values[1]) == "beta");

    const auto& tensor = file.tensor("weight");
    CHECK(tensor.dimensions == ember::Shape({2, 2}));
    CHECK(tensor.type == 0);
    CHECK(tensor.offset == 0);
    CHECK(tensor.byte_size.has_value());
    CHECK(*tensor.byte_size == 16);
    const auto payload = file.tensor_data(bytes, "weight");
    CHECK(payload.size() == 16);
    CHECK(std::to_integer<std::uint8_t>(payload[2]) == 128);
    CHECK(std::to_integer<std::uint8_t>(payload[3]) == 63);
    const auto decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({2, 2}));
    CHECK(decoded.at(0) == 1.0F);
    CHECK(decoded.at(1) == 2.0F);
    CHECK(decoded.at(2) == 3.0F);
    CHECK(decoded.at(3) == 4.0F);
}

void gguf_parser_uses_default_alignment_when_missing() {
    GgufFixtureOptions options;
    options.include_alignment = false;
    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.alignment == 32);
}

void gguf_parser_rejects_bad_magic_unsupported_version_and_truncation() {
    auto bad_magic = make_gguf_fixture();
    bad_magic[0] = std::byte{'B'};
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(bad_magic);
    });

    GgufFixtureOptions old_version;
    old_version.version = 2;
    const auto unsupported = make_gguf_fixture(old_version);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(unsupported);
    });

    const std::array<std::byte, 7> truncated{};
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(truncated);
    });
}

void gguf_parser_rejects_invalid_alignment_and_duplicate_metadata() {
    GgufFixtureOptions bad_alignment;
    bad_alignment.alignment = 7;
    const auto bad_alignment_bytes = make_gguf_fixture(bad_alignment);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(bad_alignment_bytes);
    });

    GgufFixtureOptions wrong_alignment_type;
    wrong_alignment_type.alignment_type = 5;
    const auto wrong_alignment_bytes = make_gguf_fixture(wrong_alignment_type);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(wrong_alignment_bytes);
    });

    GgufFixtureOptions duplicate;
    duplicate.duplicate_metadata = true;
    const auto duplicate_bytes = make_gguf_fixture(duplicate);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(duplicate_bytes);
    });
}

void gguf_parser_rejects_bad_dimensions_names_and_array_types() {
    GgufFixtureOptions no_dimensions;
    no_dimensions.dimension_count = 0;
    no_dimensions.dimensions.clear();
    const auto no_dimensions_bytes = make_gguf_fixture(no_dimensions);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(no_dimensions_bytes);
    });

    GgufFixtureOptions null_name;
    null_name.null_tensor_name = true;
    const auto null_name_bytes = make_gguf_fixture(null_name);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(null_name_bytes);
    });

    GgufFixtureOptions bad_array;
    bad_array.malformed_array_type = true;
    const auto bad_array_bytes = make_gguf_fixture(bad_array);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(bad_array_bytes);
    });
}

void gguf_parser_checks_tensor_offsets_and_payload_bounds() {
    GgufFixtureOptions misaligned;
    misaligned.tensor_offset = 1;
    const auto misaligned_bytes = make_gguf_fixture(misaligned);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(misaligned_bytes);
    });

    GgufFixtureOptions out_of_bounds;
    out_of_bounds.tensor_offset = 32;
    const auto out_of_bounds_bytes = make_gguf_fixture(out_of_bounds);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(out_of_bounds_bytes);
    });

    GgufFixtureOptions truncated_payload;
    truncated_payload.truncate_tensor = true;
    const auto truncated_bytes = make_gguf_fixture(truncated_payload);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(truncated_bytes);
    });
}

void gguf_parser_recognizes_q4_k_layout_and_payload_bounds() {
    GgufFixtureOptions quantized;
    quantized.tensor_type = 12;
    quantized.dimension_count = 1;
    quantized.dimensions = ember::Shape{256};
    quantized.use_raw_tensor_payload = true;
    quantized.raw_tensor_payload = std::vector<std::uint8_t>(144, 0);
    const auto bytes = make_gguf_fixture(quantized);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor("weight").type == 12);
    CHECK(file.tensor("weight").byte_size == 144U);
    CHECK(file.tensor_data(bytes, "weight").size() == 144U);
}

void gguf_parser_decodes_f16_to_f32_with_subnormals_and_special_values() {
    GgufFixtureOptions options;
    options.tensor_type = 1;
    options.dimension_count = 1;
    options.dimensions = ember::Shape{9};
    options.use_raw_tensor_payload = true;
    options.raw_tensor_payload = {
        0x00, 0x3c, // +1
        0x00, 0xc0, // -2
        0x01, 0x00, // smallest positive subnormal
        0x01, 0x80, // smallest negative subnormal
        0x00, 0x00, // +0
        0x00, 0x80, // -0
        0x00, 0x7c, // +infinity
        0x00, 0xfc, // -infinity
        0x00, 0x7e  // quiet NaN
    };
    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor("weight").byte_size == 18U);
    const ember::Tensor decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({9}));
    CHECK(decoded.at(0) == 1.0F);
    CHECK(decoded.at(1) == -2.0F);
    CHECK(decoded.at(2) == std::ldexp(1.0F, -24));
    CHECK(decoded.at(3) == -std::ldexp(1.0F, -24));
    CHECK(decoded.at(4) == 0.0F && !std::signbit(decoded.at(4)));
    CHECK(decoded.at(5) == 0.0F && std::signbit(decoded.at(5)));
    CHECK(std::isinf(decoded.at(6)) && !std::signbit(decoded.at(6)));
    CHECK(std::isinf(decoded.at(7)) && std::signbit(decoded.at(7)));
    CHECK(std::isnan(decoded.at(8)));

    GgufFixtureOptions truncated;
    truncated.tensor_type = 1;
    truncated.dimension_count = 1;
    truncated.dimensions = ember::Shape{9};
    truncated.use_raw_tensor_payload = true;
    truncated.raw_tensor_payload = {0x00, 0x3c};
    const auto truncated_bytes = make_gguf_fixture(truncated);
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(truncated_bytes);
    });
}

void gguf_parser_decodes_bf16_to_f32_with_subnormals_and_special_values() {
    GgufFixtureOptions options;
    options.tensor_type = 30;
    options.dimension_count = 1;
    options.dimensions = ember::Shape{9};
    options.use_raw_tensor_payload = true;
    options.raw_tensor_payload = {
        0x80, 0x3f, // +1
        0x00, 0xc0, // -2
        0x01, 0x00, // smallest positive subnormal
        0x01, 0x80, // smallest negative subnormal
        0x00, 0x00, // +0
        0x00, 0x80, // -0
        0x80, 0x7f, // +infinity
        0x80, 0xff, // -infinity
        0xc1, 0x7f  // NaN
    };
    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor("weight").byte_size == 18U);
    const ember::Tensor decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({9}));
    CHECK(decoded.at(0) == 1.0F);
    CHECK(decoded.at(1) == -2.0F);
    CHECK(decoded.at(2) == std::ldexp(1.0F, -133));
    CHECK(decoded.at(3) == -std::ldexp(1.0F, -133));
    CHECK(decoded.at(4) == 0.0F && !std::signbit(decoded.at(4)));
    CHECK(decoded.at(5) == 0.0F && std::signbit(decoded.at(5)));
    CHECK(std::isinf(decoded.at(6)) && !std::signbit(decoded.at(6)));
    CHECK(std::isinf(decoded.at(7)) && std::signbit(decoded.at(7)));
    CHECK(std::isnan(decoded.at(8)));
}

void gguf_parser_decodes_q4_0_packed_nibbles() {
    GgufFixtureOptions options;
    options.tensor_type = 2;
    options.dimension_count = 1;
    options.dimensions = ember::Shape{32};
    options.use_raw_tensor_payload = true;
    options.raw_tensor_payload = {0x00, 0x38}; // F16 scale = 0.5.
    for (std::uint8_t index = 0; index < 16; ++index) {
        options.raw_tensor_payload.push_back(static_cast<std::uint8_t>(
            ((15U - index) << 4U) | index));
    }

    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor("weight").byte_size == 18U);
    const ember::Tensor decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({32}));
    for (std::size_t index = 0; index < 16; ++index) {
        check_near(decoded.at(index), (static_cast<float>(index) - 8.0F) * 0.5F);
        check_near(decoded.at(index + 16), (7.0F - static_cast<float>(index)) * 0.5F);
    }

    GgufFixtureOptions invalid_shape;
    invalid_shape.tensor_type = 2;
    invalid_shape.dimension_count = 1;
    invalid_shape.dimensions = ember::Shape{31};
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(make_gguf_fixture(invalid_shape));
    });

    GgufFixtureOptions invalid_row_shape;
    invalid_row_shape.tensor_type = 2;
    invalid_row_shape.dimension_count = 2;
    invalid_row_shape.dimensions = ember::Shape{16, 2};
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(make_gguf_fixture(invalid_row_shape));
    });

    GgufFixtureOptions truncated;
    truncated.tensor_type = 2;
    truncated.dimension_count = 1;
    truncated.dimensions = ember::Shape{32};
    truncated.use_raw_tensor_payload = true;
    truncated.raw_tensor_payload = {0x00, 0x38};
    expect_throws<ember::formats::GgufError>([&] {
        (void)ember::formats::GgufParser::parse(make_gguf_fixture(truncated));
    });
}


void gguf_parser_decodes_q4_0_multiple_blocks_signed_and_zero_scales() {
    GgufFixtureOptions options;
    options.tensor_type = 2;
    options.dimension_count = 1;
    options.dimensions = ember::Shape{96};
    options.use_raw_tensor_payload = true;

    // First block: d=+0.5, low nibble 8 -> 0, high nibble 9 -> +0.5.
    options.raw_tensor_payload = {0x00, 0x38};
    for (std::size_t i = 0; i < 16; ++i) options.raw_tensor_payload.push_back(0x98);

    // Second block: d=0, so every quantized value dequantizes to zero.
    options.raw_tensor_payload.push_back(0x00);
    options.raw_tensor_payload.push_back(0x00);
    for (std::size_t i = 0; i < 16; ++i) options.raw_tensor_payload.push_back(0xff);

    // Third block: d=-0.5 verifies that a signed block scale is preserved.
    options.raw_tensor_payload.push_back(0x00);
    options.raw_tensor_payload.push_back(0xb8);
    for (std::size_t i = 0; i < 16; ++i) options.raw_tensor_payload.push_back(0x98);

    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor("weight").byte_size == 54U);
    const ember::Tensor decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({96}));
    for (std::size_t i = 0; i < 16; ++i) {
        CHECK(decoded.at(i) == 0.0F);
        CHECK(decoded.at(i + 16) == 0.5F);
        CHECK(decoded.at(i + 32) == 0.0F);
        CHECK(decoded.at(i + 48) == 0.0F);
        CHECK(decoded.at(i + 64) == 0.0F);
        CHECK(decoded.at(i + 80) == -0.5F);
    }
}

void gguf_parser_decodes_q4_q5_q8_and_k_quant_blocks() {
    const auto decode = [](std::uint32_t type, std::size_t elements,
                           std::vector<std::uint8_t> payload) {
        GgufFixtureOptions options;
        options.tensor_type = type;
        options.dimension_count = 1;
        options.dimensions = ember::Shape{elements};
        options.use_raw_tensor_payload = true;
        options.raw_tensor_payload = std::move(payload);
        const auto bytes = make_gguf_fixture(options);
        const auto file = ember::formats::GgufParser::parse(bytes);
        const auto decoded = file.load_f32_tensor(bytes, "weight");
        CHECK(decoded.shape() == ember::Shape({elements}));
        return decoded;
    };

    // Q4_1: d=0.5, m=1, packed nibbles 1 and 2.
    std::vector<std::uint8_t> q4_1{0x00, 0x38, 0x00, 0x3c};
    q4_1.insert(q4_1.end(), 16, 0x21);
    const auto q4 = decode(3, 32, std::move(q4_1));
    CHECK(q4.at(0) == 1.5F && q4.at(16) == 2.0F);

    // Q5_0: d=0.5 and signed 5-bit values -8 / -7.
    std::vector<std::uint8_t> q5_0{0x00, 0x38, 0, 0, 0, 0};
    q5_0.insert(q5_0.end(), 16, 0x98);
    const auto q5s = decode(6, 32, std::move(q5_0));
    CHECK(q5s.at(0) == -4.0F && q5s.at(16) == -3.5F);

    // Q5_1: affine 5-bit values, with zero high bits.
    std::vector<std::uint8_t> q5_1{0x00, 0x38, 0x00, 0x3c, 0, 0, 0, 0};
    q5_1.insert(q5_1.end(), 16, 0x21);
    const auto q5a = decode(7, 32, std::move(q5_1));
    CHECK(q5a.at(0) == 1.5F && q5a.at(16) == 2.0F);

    // Q8_1 stores d and an auxiliary sum; only d participates in decoding.
    std::vector<std::uint8_t> q8_1{0x00, 0x38, 0, 0};
    q8_1.push_back(1);
    q8_1.insert(q8_1.end(), 31, 0xff);
    const auto q8 = decode(9, 32, std::move(q8_1));
    CHECK(q8.at(0) == 0.5F && q8.at(1) == -0.5F);

    // IQ4_NL non-linear lookup table (scale 0.5, indices 0 and 8).
    std::vector<std::uint8_t> iq4{0x00, 0x38};
    iq4.insert(iq4.end(), 16, 0x80);
    const auto iq = decode(20, 32, std::move(iq4));
    CHECK(iq.at(0) == -63.5F && iq.at(16) == 0.5F);

    // Q1_0 and Q2_0 use their own smaller block sizes.
    std::vector<std::uint8_t> q1{0x00, 0x38};
    q1.insert(q1.end(), 8, 0xff);
    q1.insert(q1.end(), 8, 0x00);
    const auto q1_tensor = decode(41, 128, std::move(q1));
    CHECK(q1_tensor.at(0) == 0.5F && q1_tensor.at(127) == -0.5F);
    std::vector<std::uint8_t> q2{0x00, 0x38};
    q2.insert(q2.end(), 16, 0xe4);
    const auto q2_tensor = decode(42, 64, std::move(q2));
    CHECK(q2_tensor.at(0) == -0.5F && q2_tensor.at(1) == 0.0F
        && q2_tensor.at(2) == 0.5F && q2_tensor.at(3) == 1.0F);

    // IQ4_XS stores a signed 6-bit scale per 32-value subgroup.
    std::vector<std::uint8_t> iq4_xs(136, 0);
    iq4_xs[0] = 0x00; iq4_xs[1] = 0x38; // d=0.5
    iq4_xs[2] = 0x01; // high two scale bits make the first scale -16
    iq4_xs[8] = 0x80; // lookup values -127 and +1
    const auto iq4xs = decode(23, 256, std::move(iq4_xs));
    CHECK(iq4xs.at(0) == 1016.0F && iq4xs.at(16) == -8.0F);

    // Ternary formats use base-3 packed values; all-zero payloads decode to -scale.
    std::vector<std::uint8_t> tq1(54, 0);
    tq1[52] = 0x00; tq1[53] = 0x3c;
    const auto tq1_tensor = decode(34, 256, std::move(tq1));
    CHECK(tq1_tensor.at(0) == -1.0F && tq1_tensor.at(255) == -1.0F);
    std::vector<std::uint8_t> tq2(66, 0);
    tq2[64] = 0x00; tq2[65] = 0x3c;
    const auto tq2_tensor = decode(35, 256, std::move(tq2));
    CHECK(tq2_tensor.at(0) == -1.0F && tq2_tensor.at(255) == -1.0F);
    std::vector<std::uint8_t> ptq1(28, 0);
    ptq1[26] = 0x00; ptq1[27] = 0x3c;
    const auto ptq1_tensor = decode(143, 128, std::move(ptq1));
    CHECK(ptq1_tensor.at(0) == -1.0F && ptq1_tensor.at(127) == -1.0F);

    // MXFP4 uses E8M0 scaling; NVFP4 uses four UE4M3 group scales.
    std::vector<std::uint8_t> mxfp4(17, 0);
    mxfp4[0] = 127; mxfp4[1] = 0x21;
    const auto mxfp4_tensor = decode(39, 32, std::move(mxfp4));
    CHECK(mxfp4_tensor.at(0) == 0.25F && mxfp4_tensor.at(16) == 0.5F);
    std::vector<std::uint8_t> nvfp4(36, 0);
    nvfp4[0] = 0x38; nvfp4[1] = 0x38; nvfp4[2] = 0x38; nvfp4[3] = 0x38;
    nvfp4[4] = 0x21;
    const auto nvfp4_tensor = decode(40, 64, std::move(nvfp4));
    CHECK(nvfp4_tensor.at(0) == 0.5F && nvfp4_tensor.at(8) == 1.0F);

    // FP8 E4M3 normal, negative and subnormal values.
    const auto fp8 = decode(43, 4, {0x38, 0xb8, 0x01, 0x7f});
    CHECK(fp8.at(0) == 1.0F && fp8.at(1) == -1.0F
        && fp8.at(2) == (1.0F / 512.0F) && std::isnan(fp8.at(3)));
    const auto i8 = decode(24, 2, {0xfe, 0x02});
    CHECK(i8.at(0) == -2.0F && i8.at(1) == 2.0F);

    // Zero-filled superblocks exercise all K-family layouts and the Q8_K size.
    const std::array<std::pair<std::uint32_t, std::size_t>, 6> k_types{{
        {10, 84}, {11, 110}, {12, 144}, {13, 176}, {14, 210}, {15, 292}}};
    for (const auto& [type, byte_count] : k_types) {
        const auto decoded = decode(type, 256, std::vector<std::uint8_t>(byte_count, 0));
        for (const float value : decoded.values()) CHECK(value == 0.0F);
    }

    // Verify scale placement and signed/affine decoding with non-zero K blocks.
    std::vector<std::uint8_t> q2k(84, 0);
    for (std::size_t i = 0; i < 8; ++i) q2k[i] = 0x21;
    q2k[16] = 0xe4;
    q2k[80] = 0x00; q2k[81] = 0x3c;
    q2k[82] = 0x00; q2k[83] = 0x3c;
    const auto q2k_tensor = decode(10, 256, std::move(q2k));
    CHECK(q2k_tensor.at(0) == -2.0F && q2k_tensor.at(32) == -1.0F
        && q2k_tensor.at(64) == 0.0F && q2k_tensor.at(96) == 1.0F);

    std::vector<std::uint8_t> q4k(144, 0);
    q4k[0] = 0x00; q4k[1] = 0x3c;
    q4k[2] = 0x00; q4k[3] = 0x3c;
    q4k[4] = 1; q4k[8] = 2;
    q4k[16] = 0x21;
    const auto q4k_tensor = decode(12, 256, std::move(q4k));
    CHECK(q4k_tensor.at(0) == -1.0F && q4k_tensor.at(1) == -2.0F
        && q4k_tensor.at(32) == 0.0F);

    std::vector<std::uint8_t> q3k(110, 0);
    q3k[32] = 0xe4;
    q3k[108] = 0x00; q3k[109] = 0x3c; // d=1
    const auto q3k_tensor = decode(11, 256, std::move(q3k));
    CHECK(q3k_tensor.at(0) == 128.0F);

    std::vector<std::uint8_t> q5k(176, 0);
    q5k[0] = 0x00; q5k[1] = 0x3c;
    q5k[2] = 0x00; q5k[3] = 0x3c;
    q5k[4] = 1; q5k[8] = 2;
    q5k[48] = 0x21;
    const auto q5k_tensor = decode(13, 256, std::move(q5k));
    CHECK(q5k_tensor.at(0) == -1.0F && q5k_tensor.at(32) == 0.0F);

    std::vector<std::uint8_t> q6k(210, 0);
    q6k[192] = 1;
    q6k[208] = 0x00; q6k[209] = 0x3c;
    const auto q6k_tensor = decode(14, 256, std::move(q6k));
    CHECK(q6k_tensor.at(0) == -32.0F);

    std::vector<std::uint8_t> q8k(292, 0);
    q8k[2] = 0x00; q8k[3] = 0x3f; // F32 d=0.5
    q8k[4] = 2;
    const auto q8k_tensor = decode(15, 256, std::move(q8k));
    CHECK(q8k_tensor.at(0) == 1.0F);

}

void gguf_parser_decodes_q4_k_and_rejects_invalid_scale() {
    GgufFixtureOptions options;
    options.tensor_type = 12;
    options.dimension_count = 1;
    options.dimensions = ember::Shape{256};
    options.use_raw_tensor_payload = true;
    options.raw_tensor_payload = std::vector<std::uint8_t>(144, 0);
    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    const auto decoded = file.load_f32_tensor(bytes, "weight");
    CHECK(decoded.shape() == ember::Shape({256}));
    for (const float value : decoded.values()) CHECK(value == 0.0F);

    GgufFixtureOptions invalid_scale;
    invalid_scale.tensor_type = 2;
    invalid_scale.dimension_count = 1;
    invalid_scale.dimensions = ember::Shape{32};
    invalid_scale.use_raw_tensor_payload = true;
    invalid_scale.raw_tensor_payload = {0x00, 0x7c};
    for (std::size_t i = 0; i < 16; ++i) invalid_scale.raw_tensor_payload.push_back(0x88);
    const auto invalid_bytes = make_gguf_fixture(invalid_scale);
    const auto invalid_file = ember::formats::GgufParser::parse(invalid_bytes);
    expect_throws<ember::formats::GgufError>([&] {
        (void)invalid_file.load_f32_tensor(invalid_bytes, "weight");
    });
}

void gguf_parser_accepts_metadata_only_files_without_tensor_blob() {
    GgufFixtureOptions options;
    options.include_tensor = false;
    const auto bytes = make_gguf_fixture(options);
    const auto file = ember::formats::GgufParser::parse(bytes);
    CHECK(file.tensor_count == 0);
    CHECK(file.tensors.empty());
    CHECK(file.data_start == bytes.size());
}

}  // namespace

int main() {
    const std::array<TestCase, 88> tests{{
        {"constructs zero-initialized tensor", constructs_zero_initialized_tensor},
        {"constructs scalar and empty tensors", constructs_scalar_and_empty_tensors},
        {"rejects incorrect data size", rejects_data_with_incorrect_element_count},
        {"rejects shape size overflow", rejects_shape_size_overflow},
        {"checks index bounds", checks_index_bounds},
        {"adds tensors without mutating inputs", adds_tensors_without_mutating_inputs},
        {"adds scalar and empty tensors", adds_scalar_and_empty_tensors},
        {"rejects mismatched addition shapes", rejects_mismatched_addition_shapes},
        {"multiplies rectangular matrices", multiplies_rectangular_matrices},
        {"multiplies non-square output", multiplies_non_square_output},
        {"handles zero inner dimension", handles_zero_inner_dimension},
        {"handles empty output dimensions", handles_empty_output_dimensions},
        {"rejects non-matrix operands", rejects_non_matrix_operands},
        {"rejects incompatible inner dimensions", rejects_incompatible_inner_dimensions},
        {"reduces all elements", reduces_all_elements_with_wide_accumulation},
        {"empty sum is zero", empty_tensor_sum_is_zero},
        {"softmax normalizes vector", softmax_normalizes_vector},
        {"softmax stable for large logits", softmax_is_stable_for_large_logits},
        {"softmax handles empty vector", softmax_handles_empty_vector},
        {"softmax handles infinities", softmax_handles_infinities_explicitly},
        {"softmax rejects NaN and all negative infinity", softmax_rejects_nan_and_all_negative_infinity},
        {"softmax rejects non-vector inputs", softmax_rejects_non_vector_inputs},
        {"activation functions match reference values", activation_functions_match_reference_values},
        {"activation functions handle extreme values", activation_functions_handle_extreme_values},
        {"activation functions propagate NaN", activation_functions_propagate_nan},
        {"RMSNorm normalizes vector", rms_norm_normalizes_vector},
        {"RMSNorm applies learned weights", rms_norm_applies_learned_weights},
        {"RMSNorm handles empty vector", rms_norm_handles_empty_vectors},
        {"RMSNorm rejects invalid inputs", rms_norm_rejects_invalid_shapes_epsilon_and_non_finite_values},
        {"RMSNorm last dimension normalizes matrix rows", rms_norm_last_dim_normalizes_each_matrix_row},
        {"RMSNorm last dimension applies shared weights", rms_norm_last_dim_applies_shared_weights},
        {"RMSNorm last dimension supports higher rank and empty batches", rms_norm_last_dim_supports_higher_rank_and_empty_batches},
        {"RMSNorm last dimension rejects invalid inputs", rms_norm_last_dim_rejects_invalid_inputs},
        {"RoPE rotates split-half pairs at the requested position", rope_rotates_split_half_pairs_at_the_requested_position},
        {"RoPE rotates attention heads independently", rope_rotates_attention_heads_independently},
        {"RoPE uses absolute position offsets without mutation", rope_uses_absolute_position_offset_without_mutating_input},
        {"RoPE preserves empty sequence shape", rope_preserves_empty_sequence_shape},
        {"RoPE rejects invalid shapes and parameters", rope_rejects_invalid_shapes_parameters_and_position_overflow},
        {"causal attention masks future keys", causal_attention_masks_future_keys},
        {"grouped-query attention maps shared KV heads", grouped_query_attention_maps_query_heads_to_shared_kv_heads},
        {"causal attention supports incremental offsets", causal_attention_supports_incremental_position_offsets},
        {"causal attention preserves empty query sequences", causal_attention_preserves_empty_query_sequences},
        {"causal attention rejects invalid inputs", causal_attention_rejects_invalid_shapes_heads_positions_and_values},




        {"Qwen2 model forward runs embedding decoder and tied logits", qwen2_model_forward_runs_embedding_decoder_and_tied_logits},
        {"Qwen2 model forward runs multiple decoder layers", qwen2_model_forward_runs_multiple_decoder_layers_in_order},
        {"Qwen2 incremental KV cache matches full prefill logits", qwen2_incremental_kv_cache_matches_full_prefill_logits},
        {"Qwen2 model forward supports empty sequences", qwen2_model_forward_supports_empty_sequences},
        {"Qwen2 model forward rejects invalid inputs", qwen2_model_forward_rejects_invalid_ids_layers_and_shapes},
        {"embedding lookup copies vocabulary rows in order", embedding_lookup_copies_requested_vocabulary_rows_in_order},
        {"embedding lookup supports empty and single-token sequences", embedding_lookup_supports_empty_sequences_and_single_tokens},
        {"embedding lookup rejects invalid matrices and token IDs", embedding_lookup_rejects_invalid_matrices_and_token_ids},
        {"Qwen2 LM head applies final RMSNorm and projects logits", qwen2_lm_head_applies_final_rms_norm_and_projects_vocabulary_logits},
        {"Qwen2 LM head supports empty sequences and tied embeddings", qwen2_lm_head_supports_empty_sequences_and_tied_embeddings},
        {"Qwen2 LM head rejects incompatible shapes", qwen2_lm_head_rejects_incompatible_hidden_norm_and_projection_shapes},
        {"Qwen2 decoder layer matches single-token reference", qwen2_decoder_layer_matches_single_token_reference},
        {"Qwen2 decoder layer matches independent golden output", qwen2_decoder_layer_matches_independent_golden_output},
        {"Qwen2 decoder layer does not leak future tokens", qwen2_decoder_layer_does_not_leak_future_tokens},
        {"Qwen2 decoder layer preserves empty sequences", qwen2_decoder_layer_preserves_empty_sequences},
        {"Qwen2 decoder layer rejects incompatible configs and weights", qwen2_decoder_layer_rejects_incompatible_configs_and_weights},
        {"Qwen2 MLP composes gate up SwiGLU and down projections", qwen2_mlp_composes_gate_up_swiglu_and_down_projections},
        {"Qwen2 MLP supports projection biases", qwen2_mlp_supports_projection_biases},
        {"Qwen2 MLP supports empty sequences", qwen2_mlp_supports_empty_sequence_batches},
        {"Qwen2 MLP rejects incompatible weights and biases", qwen2_mlp_rejects_incompatible_weights_and_biases},
        {"linear projects rows with output-by-input weights and bias", linear_projects_rows_with_output_by_input_weights_and_bias},
        {"linear supports no bias and empty inner dimensions", linear_supports_no_bias_and_empty_inner_dimensions},
        {"linear rejects invalid ranks dimensions and bias", linear_rejects_invalid_ranks_dimensions_and_bias},
        {"SwiGLU applies SiLU gate times up", swiglu_applies_silu_gate_times_up},
        {"SwiGLU supports matrix and empty inputs", swiglu_supports_matrix_and_empty_activations_and_rejects_mismatches},
        {"graph composes elementwise and softmax operators", graph_composes_elementwise_and_softmax_operators},
        {"graph executes matrix multiplication", graph_executes_matrix_multiplication},
        {"graph executes weighted RMSNorm", graph_executes_weighted_rms_norm},
        {"graph validates feeds", graph_rejects_missing_wrong_and_unexpected_inputs},
        {"graph builder validates node references", graph_builder_rejects_invalid_references_and_duplicate_names},
        {"graph requires outputs", graph_requires_at_least_one_output},
        {"GGUF parser reads metadata arrays and F32 tensor", gguf_parser_reads_header_metadata_arrays_and_f32_tensor},
        {"GGUF parser uses default alignment", gguf_parser_uses_default_alignment_when_missing},
        {"GGUF parser rejects bad magic and version", gguf_parser_rejects_bad_magic_unsupported_version_and_truncation},
        {"GGUF parser rejects invalid alignment and duplicates", gguf_parser_rejects_invalid_alignment_and_duplicate_metadata},
        {"GGUF parser rejects malformed descriptors", gguf_parser_rejects_bad_dimensions_names_and_array_types},
        {"GGUF parser validates tensor bounds", gguf_parser_checks_tensor_offsets_and_payload_bounds},
        {"GGUF parser recognizes Q4_K layout and payload bounds", gguf_parser_recognizes_q4_k_layout_and_payload_bounds},
        {"GGUF parser accepts metadata-only files", gguf_parser_accepts_metadata_only_files_without_tensor_blob},
        {"GGUF parser decodes F16 subnormals and special values", gguf_parser_decodes_f16_to_f32_with_subnormals_and_special_values},
        {"GGUF parser decodes BF16 subnormals and special values", gguf_parser_decodes_bf16_to_f32_with_subnormals_and_special_values},
        {"GGUF parser decodes Q4_0 packed nibbles", gguf_parser_decodes_q4_0_packed_nibbles},
        {"GGUF parser decodes Q4_0 multiple blocks signed and zero scales", gguf_parser_decodes_q4_0_multiple_blocks_signed_and_zero_scales},
        {"GGUF parser decodes Q4_K and rejects invalid scales", gguf_parser_decodes_q4_k_and_rejects_invalid_scale},
        {"GGUF parser decodes Q4, Q5, Q8 and K quant blocks", gguf_parser_decodes_q4_q5_q8_and_k_quant_blocks},
    }};

    std::size_t failures = 0;
    for (const TestCase& test : tests) {
        try {
            test.run();
            std::cout << "[PASS] " << test.name << '\n';
        } catch (const std::exception& error) {
            ++failures;
            std::cerr << "[FAIL] " << test.name << ": " << error.what() << '\n';
        }
    }
    std::cout << tests.size() - failures << '/' << tests.size() << " tests passed\n";
    return failures == 0 ? 0 : 1;
}
