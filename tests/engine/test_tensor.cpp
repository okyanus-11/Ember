#include "ember/graph/graph.hpp"
#include "ember/ops/activation.hpp"
#include "ember/ops/elementwise.hpp"
#include "ember/ops/matmul.hpp"
#include "ember/ops/normalization.hpp"
#include "ember/ops/reduction.hpp"
#include "ember/ops/softmax.hpp"
#include "ember/tensor/tensor.hpp"

#include <array>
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

}  // namespace

int main() {
    const std::array<TestCase, 35> tests{{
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
        {"graph composes elementwise and softmax operators", graph_composes_elementwise_and_softmax_operators},
        {"graph executes matrix multiplication", graph_executes_matrix_multiplication},
        {"graph executes weighted RMSNorm", graph_executes_weighted_rms_norm},
        {"graph validates feeds", graph_rejects_missing_wrong_and_unexpected_inputs},
        {"graph builder validates node references", graph_builder_rejects_invalid_references_and_duplicate_inputs},
        {"graph requires outputs", graph_requires_at_least_one_output},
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
