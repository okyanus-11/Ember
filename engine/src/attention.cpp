#include "ember/ops/attention.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ember::ops {
namespace {

void require_finite_values(const Tensor& tensor, const char* label) {
    for (const float value : tensor.values()) {
        if (!std::isfinite(value)) {
            throw std::domain_error(std::string("attention ") + label + " must contain only finite values");
        }
    }
}

}  // namespace

Tensor causal_attention(
    const Tensor& queries,
    const Tensor& keys,
    const Tensor& values,
    const std::size_t query_position_offset) {
    if (queries.rank() != 3 || keys.rank() != 3 || values.rank() != 3) {
        throw std::invalid_argument("causal attention expects rank-3 sequence/head tensors");
    }
    if (keys.shape() != values.shape()) {
        throw std::invalid_argument("attention keys and values must have identical shapes");
    }

    const std::size_t query_length = queries.shape()[0];
    const std::size_t query_heads = queries.shape()[1];
    const std::size_t key_length = keys.shape()[0];
    const std::size_t key_value_heads = keys.shape()[1];
    const std::size_t head_dimension = queries.shape()[2];

    if (query_heads == 0 || key_value_heads == 0 || head_dimension == 0) {
        throw std::invalid_argument("attention head counts and head dimension must be nonzero");
    }
    if (keys.shape()[2] != head_dimension) {
        throw std::invalid_argument("attention query, key, and value head dimensions must match");
    }
    if (query_heads % key_value_heads != 0) {
        throw std::invalid_argument("attention query head count must be divisible by key/value head count");
    }
    if (query_length > 0) {
        if (query_position_offset > std::numeric_limits<std::size_t>::max() - query_length) {
            throw std::overflow_error("attention query position range overflows size_t");
        }
        if (query_position_offset + query_length > key_length) {
            throw std::invalid_argument("attention keys do not contain every query position");
        }
    }

    Tensor output(queries.shape());
    if (query_length == 0) return output;

    require_finite_values(queries, "queries");
    require_finite_values(keys, "keys");
    require_finite_values(values, "values");

    const std::size_t queries_per_key_value_head = query_heads / key_value_heads;
    const double scale = 1.0 / std::sqrt(static_cast<double>(head_dimension));
    std::vector<double> scores(key_length);
    const auto query_data = queries.values();
    const auto key_data = keys.values();
    const auto value_data = values.values();
    auto output_data = output.values();

    for (std::size_t query_index = 0; query_index < query_length; ++query_index) {
        const std::size_t query_position = query_position_offset + query_index;
        const std::size_t allowed_key_count = query_position + 1;
        for (std::size_t query_head = 0; query_head < query_heads; ++query_head) {
            const std::size_t key_value_head = query_head / queries_per_key_value_head;
            const std::size_t query_offset =
                (query_index * query_heads + query_head) * head_dimension;
            double maximum_score = -std::numeric_limits<double>::infinity();

            for (std::size_t key_index = 0; key_index < allowed_key_count; ++key_index) {
                const std::size_t key_offset =
                    (key_index * key_value_heads + key_value_head) * head_dimension;
                double dot_product = 0.0;
                for (std::size_t dimension = 0; dimension < head_dimension; ++dimension) {
                    dot_product += static_cast<double>(query_data[query_offset + dimension])
                        * static_cast<double>(key_data[key_offset + dimension]);
                }
                const double score = dot_product * scale;
                if (!std::isfinite(score)) {
                    throw std::domain_error("attention score is not finite");
                }
                scores[key_index] = score;
                maximum_score = std::max(maximum_score, score);
            }

            double denominator = 0.0;
            for (std::size_t key_index = 0; key_index < allowed_key_count; ++key_index) {
                const double weight = std::exp(scores[key_index] - maximum_score);
                scores[key_index] = weight;
                denominator += weight;
            }

            for (std::size_t dimension = 0; dimension < head_dimension; ++dimension) {
                double accumulated = 0.0;
                for (std::size_t key_index = 0; key_index < allowed_key_count; ++key_index) {
                    const std::size_t value_offset =
                        (key_index * key_value_heads + key_value_head) * head_dimension;
                    const double weight = scores[key_index] / denominator;
                    accumulated += weight * static_cast<double>(value_data[value_offset + dimension]);
                }
                output_data[query_offset + dimension] = static_cast<float>(accumulated);
            }
        }
    }
    return output;
}

}  // namespace ember::ops
