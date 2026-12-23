#pragma once

#include <cstddef>
#include <span>
#include <vector>

namespace ember {

using Shape = std::vector<std::size_t>;

/// An owning, contiguous, row-major tensor of 32-bit floating-point values.
///
/// A rank-zero shape represents one scalar element. A shape containing a zero
/// extent represents an empty tensor. Strided views and other data types are
/// intentionally not part of this first reference implementation.
class Tensor final {
public:
    explicit Tensor(Shape shape);
    Tensor(Shape shape, std::vector<float> values);

    [[nodiscard]] const Shape& shape() const noexcept;
    [[nodiscard]] std::size_t rank() const noexcept;
    [[nodiscard]] std::size_t size() const noexcept;
    [[nodiscard]] bool empty() const noexcept;

    [[nodiscard]] float* data() noexcept;
    [[nodiscard]] const float* data() const noexcept;

    [[nodiscard]] std::span<float> values() noexcept;
    [[nodiscard]] std::span<const float> values() const noexcept;

    [[nodiscard]] float& at(std::size_t index);
    [[nodiscard]] const float& at(std::size_t index) const;

private:
    Shape shape_;
    std::vector<float> values_;
};

}  // namespace ember
