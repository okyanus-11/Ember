#include "ember/ops/embedding.hpp"

#include <stdexcept>
#include <vector>

namespace ember::ops {

Tensor embedding_lookup(
    const Tensor& embeddings,
    const std::span<const std::uint32_t> token_ids) {
    if (embeddings.rank() != 2 || embeddings.shape()[0] == 0 || embeddings.shape()[1] == 0) {
        throw std::invalid_argument(
            "embedding lookup requires a nonempty [vocabulary_size, hidden_size] matrix");
    }

    const std::size_t vocabulary_size = embeddings.shape()[0];
    const std::size_t hidden_size = embeddings.shape()[1];
    for (const std::uint32_t token_id : token_ids) {
        if (static_cast<std::size_t>(token_id) >= vocabulary_size) {
            throw std::out_of_range("embedding token ID is outside the vocabulary");
        }
    }

    Tensor output(Shape{token_ids.size(), hidden_size});
    const auto source = embeddings.values();
    auto destination = output.values();
    for (std::size_t position = 0; position < token_ids.size(); ++position) {
        const std::size_t source_offset = static_cast<std::size_t>(token_ids[position]) * hidden_size;
        const std::size_t destination_offset = position * hidden_size;
        for (std::size_t feature = 0; feature < hidden_size; ++feature) {
            destination[destination_offset + feature] = source[source_offset + feature];
        }
    }
    return output;
}

}  // namespace ember::ops
