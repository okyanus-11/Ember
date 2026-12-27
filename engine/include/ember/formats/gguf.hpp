#pragma once

#include "ember/tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace ember::formats {

enum class GgufMetadataType : std::uint32_t {
    UInt8 = 0, Int8 = 1, UInt16 = 2, Int16 = 3, UInt32 = 4, Int32 = 5,
    Float32 = 6, Bool = 7, String = 8, Array = 9, UInt64 = 10,
    Int64 = 11, Float64 = 12
};

using GgufMetadataAtom = std::variant<std::uint8_t, std::int8_t, std::uint16_t,
    std::int16_t, std::uint32_t, std::int32_t, float, bool, std::string,
    std::uint64_t, std::int64_t, double>;

struct GgufMetadataArray final {
    GgufMetadataType element_type;
    std::vector<GgufMetadataAtom> values;
};

using GgufMetadataValue = std::variant<std::uint8_t, std::int8_t, std::uint16_t,
    std::int16_t, std::uint32_t, std::int32_t, float, bool, std::string,
    GgufMetadataArray, std::uint64_t, std::int64_t, double>;

struct GgufTensorInfo final {
    std::string name;
    Shape dimensions;
    std::uint32_t type{0};
    std::uint64_t offset{0};
    std::uint64_t absolute_offset{0};
    std::optional<std::uint64_t> byte_size;
};

class GgufError final : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

/// Parsed GGUF v3 header, metadata, and tensor descriptors.
/// The source bytes remain owned by the caller.
struct GgufFile final {
    std::uint32_t version{0};
    std::uint32_t alignment{32};
    std::uint64_t tensor_count{0};
    std::uint64_t metadata_count{0};
    std::size_t data_start{0};
    std::size_t file_size{0};
    std::unordered_map<std::string, GgufMetadataValue> metadata;
    std::vector<GgufTensorInfo> tensors;

    [[nodiscard]] const GgufTensorInfo& tensor(std::string_view name) const;

    /// Return a bounded raw payload view for GGML fixed-width and recognized block-quantized types.
    /// Some recognized experimental/importance formats have a known layout but no F32 decoder yet.
    [[nodiscard]] std::span<const std::byte> tensor_data(
        std::span<const std::byte> source, std::string_view name) const;
    /// Decode supported GGUF fixed-width and block-quantized encodings into rank-preserving F32 storage.
    /// Recognized formats without a decoder fail explicitly instead of being misread.
    [[nodiscard]] Tensor load_f32_tensor(
        std::span<const std::byte> source, std::string_view name) const;
};

/// Bounds-checked little-endian GGUF v3 header/metadata/descriptor parser.
class GgufParser final {
public:
    [[nodiscard]] static GgufFile parse(std::span<const std::byte> bytes);
};

}  // namespace ember::formats
