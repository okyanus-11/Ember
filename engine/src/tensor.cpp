#include "ember/tensor/tensor.hpp"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ember {
namespace {

[[nodiscard]] std::size_t checked_element_count(const Shape& shape) {
    // A zero extent makes the final product zero regardless of the other extents.
    for (const std::size_t extent : shape) {
        if (extent == 0) {
            return 0;
        }
    }

    std::size_t count = 1;
    for (const std::size_t extent : shape) {
        if (count > std::numeric_limits<std::size_t>::max() / extent) {
            throw std::length_error("tensor shape element count overflows size_t");
        }
        count *= extent;
    }
    return count;
}

}  // namespace

Tensor::Tensor(Shape shape)
    : shape_(std::move(shape)), values_(checked_element_count(shape_), 0.0F) {}

Tensor::Tensor(Shape shape, std::vector<float> values)
    : shape_(std::move(shape)), values_(std::move(values)) {
    const std::size_t expected_size = checked_element_count(shape_);
    if (values_.size() != expected_size) {
        throw std::invalid_argument("tensor data size does not match its shape");
    }
}

const Shape& Tensor::shape() const noexcept {
    return shape_;
}

std::size_t Tensor::rank() const noexcept {
    return shape_.size();
}

std::size_t Tensor::size() const noexcept {
    return values_.size();
}

bool Tensor::empty() const noexcept {
    return values_.empty();
}

float* Tensor::data() noexcept {
    return values_.data();
}

const float* Tensor::data() const noexcept {
    return values_.data();
}

std::span<float> Tensor::values() noexcept {
    return values_;
}

std::span<const float> Tensor::values() const noexcept {
    return values_;
}

float& Tensor::at(const std::size_t index) {
    return values_.at(index);
}

const float& Tensor::at(const std::size_t index) const {
    return values_.at(index);
}

}  // namespace ember
