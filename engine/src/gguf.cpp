#include "ember/formats/gguf.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <string>
#include <unordered_set>
#include <utility>

namespace ember::formats {
namespace {

constexpr std::uint64_t kMaxEntries = 1'000'000;
constexpr std::uint64_t kMaxArrayElements = 5'000'000;
constexpr std::uint64_t kMaxStringBytes = 16U * 1024U * 1024U;
constexpr std::uint64_t kMaxAlignment = 1'048'576;
constexpr std::uint64_t kMaxKeyBytes = 65'535;
constexpr std::uint64_t kMaxTensorNameBytes = 64;

class Cursor final {
public:
    explicit Cursor(std::span<const std::byte> bytes) : bytes_(bytes) {}
    [[nodiscard]] std::size_t position() const noexcept { return position_; }
    [[nodiscard]] std::size_t remaining() const noexcept { return bytes_.size() - position_; }

    [[nodiscard]] std::uint8_t u8() {
        require(1);
        return std::to_integer<std::uint8_t>(bytes_[position_++]);
    }
    [[nodiscard]] std::uint16_t u16() {
        const auto low = static_cast<std::uint16_t>(u8());
        const auto high = static_cast<std::uint16_t>(u8());
        return static_cast<std::uint16_t>(low | static_cast<std::uint16_t>(high << 8U));
    }
    [[nodiscard]] std::uint32_t u32() {
        std::uint32_t value = 0;
        for (unsigned int i = 0; i < 4; ++i) value |= static_cast<std::uint32_t>(u8()) << (i * 8U);
        return value;
    }
    [[nodiscard]] std::uint64_t u64() {
        std::uint64_t value = 0;
        for (unsigned int i = 0; i < 8; ++i) value |= static_cast<std::uint64_t>(u8()) << (i * 8U);
        return value;
    }
    [[nodiscard]] std::int8_t i8() { return std::bit_cast<std::int8_t>(u8()); }
    [[nodiscard]] std::int16_t i16() { return std::bit_cast<std::int16_t>(u16()); }
    [[nodiscard]] std::int32_t i32() { return std::bit_cast<std::int32_t>(u32()); }
    [[nodiscard]] std::int64_t i64() { return std::bit_cast<std::int64_t>(u64()); }
    [[nodiscard]] float f32() { return std::bit_cast<float>(u32()); }
    [[nodiscard]] double f64() { return std::bit_cast<double>(u64()); }

    [[nodiscard]] std::string string(std::uint64_t max_length, bool allow_null) {
        const std::uint64_t length = u64();
        if (length > max_length || length > remaining()) {
            throw GgufError("GGUF string exceeds configured or remaining file bounds");
        }
        std::string value(static_cast<std::size_t>(length), '\0');
        for (char& ch : value) ch = static_cast<char>(u8());
        if (!allow_null && value.find('\0') != std::string::npos) {
            throw GgufError("GGUF key or tensor name contains a null byte");
        }
        return value;
    }

private:
    void require(std::size_t count) const {
        if (count > remaining()) throw GgufError("truncated GGUF file");
    }
    std::span<const std::byte> bytes_;
    std::size_t position_{0};
};

[[nodiscard]] std::size_t aligned(std::size_t position, std::uint32_t alignment) {
    const std::size_t remainder = position % alignment;
    const std::size_t padding = remainder == 0 ? 0 : alignment - remainder;
    if (position > std::numeric_limits<std::size_t>::max() - padding) {
        throw GgufError("GGUF aligned offset overflows size_t");
    }
    return position + padding;
}

[[nodiscard]] std::size_t checked_elements(const Shape& dimensions) {
    std::size_t count = 1;
    for (const std::size_t dimension : dimensions) {
        if (dimension == 0 || count > std::numeric_limits<std::size_t>::max() / dimension) {
            throw GgufError("GGUF tensor dimensions are zero or overflow size_t");
        }
        count *= dimension;
    }
    return count;
}

struct QuantBlockLayout final {
    std::uint32_t elements;
    std::uint32_t bytes;
};

[[nodiscard]] std::optional<QuantBlockLayout> quant_block_layout(const std::uint32_t type) {
    // GGML/GGUF tensor type ids. Sizes are the serialized little-endian block layouts.
    switch (type) {
    case 2: return QuantBlockLayout{32, 18};   // Q4_0
    case 3: return QuantBlockLayout{32, 20};   // Q4_1
    case 6: return QuantBlockLayout{32, 22};   // Q5_0
    case 7: return QuantBlockLayout{32, 24};   // Q5_1
    case 8: return QuantBlockLayout{32, 34};   // Q8_0
    case 9: return QuantBlockLayout{32, 36};   // Q8_1
    case 10: return QuantBlockLayout{256, 84}; // Q2_K
    case 11: return QuantBlockLayout{256, 110}; // Q3_K
    case 12: return QuantBlockLayout{256, 144}; // Q4_K
    case 13: return QuantBlockLayout{256, 176}; // Q5_K
    case 14: return QuantBlockLayout{256, 210}; // Q6_K
    case 15: return QuantBlockLayout{256, 292}; // Q8_K
    case 16: return QuantBlockLayout{256, 66};  // IQ2_XXS
    case 17: return QuantBlockLayout{256, 74};  // IQ2_XS
    case 18: return QuantBlockLayout{256, 98};  // IQ3_XXS
    case 19: return QuantBlockLayout{256, 50};  // IQ1_S
    case 20: return QuantBlockLayout{32, 18};   // IQ4_NL
    case 21: return QuantBlockLayout{256, 110}; // IQ3_S
    case 22: return QuantBlockLayout{256, 90};  // IQ2_S
    case 23: return QuantBlockLayout{256, 136}; // IQ4_XS
    case 29: return QuantBlockLayout{256, 56};  // IQ1_M
    case 34: return QuantBlockLayout{256, 54};  // TQ1_0
    case 35: return QuantBlockLayout{256, 66};  // TQ2_0
    case 39: return QuantBlockLayout{32, 17};   // MXFP4
    case 40: return QuantBlockLayout{64, 36};   // NVFP4
    case 41: return QuantBlockLayout{128, 18};  // Q1_0
    case 42: return QuantBlockLayout{64, 18};   // Q2_0
    case 143: return QuantBlockLayout{128, 28}; // PTQ1_0
    default: return std::nullopt;
    }
}

[[nodiscard]] std::optional<std::uint64_t> fixed_tensor_bytes(
    const std::uint32_t type,
    const std::size_t elements) {
    std::uint64_t bytes_per_element = 0;
    switch (type) {
    case 0: case 26: bytes_per_element = 4; break;
    case 1: case 25: case 30: bytes_per_element = 2; break;
    case 24: case 43: bytes_per_element = 1; break;
    case 27: case 28: bytes_per_element = 8; break;
    default: break;
    }
    if (bytes_per_element != 0) {
        if (elements > std::numeric_limits<std::uint64_t>::max() / bytes_per_element) {
            throw GgufError("GGUF tensor byte size overflows uint64");
        }
        return static_cast<std::uint64_t>(elements) * bytes_per_element;
    }
    const auto layout = quant_block_layout(type);
    if (!layout) return std::nullopt;
    if (elements % layout->elements != 0) {
        throw GgufError("GGUF tensor element count is not divisible by its quantization block size");
    }
    const std::uint64_t block_count = static_cast<std::uint64_t>(elements / layout->elements);
    if (block_count > std::numeric_limits<std::uint64_t>::max() / layout->bytes) {
        throw GgufError("GGUF tensor byte size overflows uint64");
    }
    return block_count * layout->bytes;
}

[[nodiscard]] bool supported_f32_decode_type(const std::uint32_t type) noexcept {
    switch (type) {
    case 0: case 1: case 2: case 3: case 6: case 7: case 8: case 9: case 10:
    case 11: case 12: case 13: case 14: case 15: case 20: case 23: case 24:
    case 25: case 26: case 27: case 28: case 30:
    case 34: case 35: case 39: case 40: case 41: case 42: case 43: case 143:
        return true;
    default:
        return false;
    }
}

[[nodiscard]] std::uint64_t minimum_atom_bytes(GgufMetadataType type) {
    switch (type) {
    case GgufMetadataType::UInt8:
    case GgufMetadataType::Int8:
    case GgufMetadataType::Bool:
        return 1;
    case GgufMetadataType::UInt16:
    case GgufMetadataType::Int16:
        return 2;
    case GgufMetadataType::UInt32:
    case GgufMetadataType::Int32:
    case GgufMetadataType::Float32:
        return 4;
    case GgufMetadataType::UInt64:
    case GgufMetadataType::Int64:
    case GgufMetadataType::Float64:
    case GgufMetadataType::String:
        return 8;
    case GgufMetadataType::Array:
        break;
    }
    throw GgufError("invalid GGUF metadata array element type");
}

[[nodiscard]] GgufMetadataAtom read_atom(Cursor& cursor, GgufMetadataType type) {
    switch (type) {
    case GgufMetadataType::UInt8: return cursor.u8();
    case GgufMetadataType::Int8: return cursor.i8();
    case GgufMetadataType::UInt16: return cursor.u16();
    case GgufMetadataType::Int16: return cursor.i16();
    case GgufMetadataType::UInt32: return cursor.u32();
    case GgufMetadataType::Int32: return cursor.i32();
    case GgufMetadataType::Float32: return cursor.f32();
    case GgufMetadataType::Bool: {
        const auto value = cursor.u8();
        if (value > 1) throw GgufError("GGUF boolean must be 0 or 1");
        return value == 1;
    }
    case GgufMetadataType::String: return cursor.string(kMaxStringBytes, true);
    case GgufMetadataType::UInt64: return cursor.u64();
    case GgufMetadataType::Int64: return cursor.i64();
    case GgufMetadataType::Float64: return cursor.f64();
    case GgufMetadataType::Array:
        break;
    }
    throw GgufError("unsupported GGUF metadata atom type");
}

[[nodiscard]] GgufMetadataValue read_value(Cursor& cursor, GgufMetadataType type) {
    if (type != GgufMetadataType::Array) {
        return std::visit([](auto&& value) -> GgufMetadataValue {
            return std::forward<decltype(value)>(value);
        }, read_atom(cursor, type));
    }

    const std::uint32_t raw_type = cursor.u32();
    if (raw_type > static_cast<std::uint32_t>(GgufMetadataType::Float64)
        || raw_type == static_cast<std::uint32_t>(GgufMetadataType::Array)) {
        throw GgufError("GGUF array has an invalid element type");
    }
    const auto element_type = static_cast<GgufMetadataType>(raw_type);
    const std::uint64_t count = cursor.u64();
    if (count > kMaxArrayElements || count > std::numeric_limits<std::size_t>::max()) {
        throw GgufError("GGUF metadata array exceeds safety limit");
    }
    const std::uint64_t minimum = minimum_atom_bytes(element_type);
    if (count > static_cast<std::uint64_t>(cursor.remaining()) / minimum) {
        throw GgufError("GGUF metadata array cannot fit in remaining file");
    }
    GgufMetadataArray array{element_type, {}};
    array.values.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i) array.values.push_back(read_atom(cursor, element_type));
    return array;
}

}  // namespace

const GgufTensorInfo& GgufFile::tensor(std::string_view name) const {
    for (const auto& info : tensors) if (info.name == name) return info;
    throw GgufError("GGUF tensor not found: " + std::string(name));
}

std::span<const std::byte> GgufFile::tensor_data(
    std::span<const std::byte> source, std::string_view name) const {
    if (source.size() != file_size) throw GgufError("GGUF source size differs from parsed file size");
    const auto& info = tensor(name);
    if (!info.byte_size) throw GgufError("GGUF tensor payload size is not supported for this type");
    const std::size_t start = static_cast<std::size_t>(info.absolute_offset);
    const std::size_t size = static_cast<std::size_t>(*info.byte_size);
    if (start > source.size() || size > source.size() - start) {
        throw GgufError("GGUF tensor payload range is outside source buffer");
    }
    return source.subspan(start, size);
}

[[nodiscard]] std::uint32_t f16_to_f32_bits(const std::uint16_t half) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000U) << 16U;
    const std::uint32_t exponent = (half >> 10U) & 0x1fU;
    std::uint32_t mantissa = half & 0x03ffU;

    if (exponent == 0U) {
        if (mantissa == 0U) return sign;

        int unbiased_exponent = -14;
        while ((mantissa & 0x0400U) == 0U) {
            mantissa <<= 1U;
            --unbiased_exponent;
        }
        mantissa &= 0x03ffU;
        const auto f32_exponent = static_cast<std::uint32_t>(unbiased_exponent + 127);
        return sign | (f32_exponent << 23U) | (mantissa << 13U);
    }

    if (exponent == 0x1fU) {
        return sign | 0x7f800000U | (mantissa << 13U);
    }

    const std::uint32_t f32_exponent = exponent + 112U;
    return sign | (f32_exponent << 23U) | (mantissa << 13U);
}

[[nodiscard]] std::uint16_t read_u16_le(
    const std::span<const std::byte> payload,
    const std::size_t offset) noexcept {
    const auto low = std::to_integer<std::uint16_t>(payload[offset]);
    const auto high = std::to_integer<std::uint16_t>(payload[offset + 1]);
    return static_cast<std::uint16_t>(low | (high << 8U));
}


Tensor GgufFile::load_f32_tensor(
    std::span<const std::byte> source, std::string_view name) const {
    const auto& info = tensor(name);
    if (!supported_f32_decode_type(info.type)) {
        throw GgufError("GGUF tensor type " + std::to_string(info.type)
            + " has a recognized payload layout but no F32 decoder in this Ember build");
    }

    const auto payload = tensor_data(source, name);
    const std::size_t element_count = checked_elements(info.dimensions);
    std::vector<float> values(element_count);
    const auto f16 = [&payload](std::size_t offset) {
        return std::bit_cast<float>(f16_to_f32_bits(read_u16_le(payload, offset)));
    };
    const auto u8 = [&payload](std::size_t offset) {
        return std::to_integer<std::uint8_t>(payload[offset]);
    };
    const auto i8 = [&u8](std::size_t offset) {
        return static_cast<int>(std::bit_cast<std::int8_t>(u8(offset)));
    };
    const auto check_payload = [&](std::size_t block_elements, std::size_t block_bytes) {
        if (element_count % block_elements != 0
            || payload.size() != (element_count / block_elements) * block_bytes) {
            throw GgufError("GGUF quantized payload size does not match tensor dimensions");
        }
    };

    if (info.type == 0) {
        check_payload(1, 4);
        for (std::size_t index = 0; index < element_count; ++index) {
            const std::size_t offset = index * 4;
            std::uint32_t bits = 0;
            for (unsigned int byte = 0; byte < 4; ++byte)
                bits |= static_cast<std::uint32_t>(u8(offset + byte)) << (byte * 8U);
            values[index] = std::bit_cast<float>(bits);
        }
    } else if (info.type == 1 || info.type == 30) {
        check_payload(1, 2);
        for (std::size_t index = 0; index < element_count; ++index) {
            const std::uint16_t bits = read_u16_le(payload, index * 2);
            if (info.type == 1) values[index] = std::bit_cast<float>(f16_to_f32_bits(bits));
            else values[index] = std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
        }
    } else if (info.type == 24 || info.type == 25 || info.type == 26
        || info.type == 27 || info.type == 28) {
        const std::size_t width = info.type == 24 ? 1U : info.type == 25 ? 2U
            : info.type == 26 ? 4U : 8U;
        check_payload(1, width);
        for (std::size_t index = 0; index < element_count; ++index) {
            const std::size_t offset = index * width;
            if (info.type == 24) values[index] = static_cast<float>(i8(offset));
            else if (info.type == 25) values[index] = static_cast<float>(std::bit_cast<std::int16_t>(read_u16_le(payload, offset)));
            else if (info.type == 26) {
                std::uint32_t bits = 0;
                for (unsigned int b = 0; b < 4; ++b) bits |= static_cast<std::uint32_t>(u8(offset + b)) << (8U * b);
                values[index] = static_cast<float>(std::bit_cast<std::int32_t>(bits));
            } else if (info.type == 27) {
                std::uint64_t bits = 0;
                for (unsigned int b = 0; b < 8; ++b) bits |= static_cast<std::uint64_t>(u8(offset + b)) << (8U * b);
                values[index] = static_cast<float>(std::bit_cast<std::int64_t>(bits));
            } else {
                std::uint64_t bits = 0;
                for (unsigned int b = 0; b < 8; ++b) bits |= static_cast<std::uint64_t>(u8(offset + b)) << (8U * b);
                values[index] = static_cast<float>(std::bit_cast<double>(bits));
            }
        }
    } else if (info.type == 43) { // OCP FP8 E4M3FN
        check_payload(1, 1);
        for (std::size_t index = 0; index < element_count; ++index) {
            const std::uint8_t bits = u8(index);
            const std::uint8_t magnitude = bits & 0x7fU;
            if (magnitude == 0x7fU) {
                values[index] = std::numeric_limits<float>::quiet_NaN();
            } else {
                const unsigned exponent = (magnitude >> 3U) & 0x0fU;
                const unsigned mantissa = magnitude & 7U;
                float value = exponent == 0 ? static_cast<float>(mantissa) / 512.0F
                    : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                        static_cast<int>(exponent) - 7);
                values[index] = (bits & 0x80U) ? -value : value;
            }
        }
    } else if (info.type == 2 || info.type == 3 || info.type == 6 || info.type == 7
        || info.type == 8 || info.type == 9 || info.type == 20 || info.type == 23
        || info.type == 34 || info.type == 35 || info.type == 39 || info.type == 40
        || info.type == 41 || info.type == 42 || info.type == 143) {
        const auto layout = *quant_block_layout(info.type);
        check_payload(layout.elements, layout.bytes);
        const std::size_t blocks = element_count / layout.elements;
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::size_t base = block * layout.bytes;
            const std::size_t out = block * layout.elements;
            if (info.type == 2) { // Q4_0
                const float d = f16(base);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto packed = u8(base + 2 + j);
                    values[out + j] = (static_cast<int>(packed & 15U) - 8) * d;
                    values[out + j + 16] = (static_cast<int>(packed >> 4U) - 8) * d;
                }
            } else if (info.type == 3) { // Q4_1
                const float d = f16(base), m = f16(base + 2);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto packed = u8(base + 4 + j);
                    values[out + j] = (packed & 15U) * d + m;
                    values[out + j + 16] = (packed >> 4U) * d + m;
                }
            } else if (info.type == 6 || info.type == 7) { // Q5_0 / Q5_1
                const float d = f16(base);
                const float m = info.type == 7 ? f16(base + 2) : 0.0F;
                const std::size_t qh_offset = base + (info.type == 7 ? 4 : 2);
                const std::size_t qs_offset = qh_offset + 4;
                const std::uint32_t qh = static_cast<std::uint32_t>(u8(qh_offset))
                    | (static_cast<std::uint32_t>(u8(qh_offset + 1)) << 8U)
                    | (static_cast<std::uint32_t>(u8(qh_offset + 2)) << 16U)
                    | (static_cast<std::uint32_t>(u8(qh_offset + 3)) << 24U);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto packed = u8(qs_offset + j);
                    const int hi0 = static_cast<int>((qh >> j) & 1U) << 4;
                    const int hi1 = static_cast<int>((qh >> (j + 12U)) & 1U) << 4;
                    const int q0 = info.type == 6 ? static_cast<int>(packed & 15U) + hi0 - 16
                                                  : static_cast<int>(packed & 15U) + hi0;
                    const int q1 = info.type == 6 ? static_cast<int>(packed >> 4U) + hi1 - 16
                                                  : static_cast<int>(packed >> 4U) + hi1;
                    values[out + j] = q0 * d + m;
                    values[out + j + 16] = q1 * d + m;
                }
            } else if (info.type == 8 || info.type == 9) { // Q8_0 / Q8_1
                const float d = f16(base);
                const std::size_t qs = base + (info.type == 9 ? 4 : 2);
                for (std::size_t j = 0; j < 32; ++j) values[out + j] = i8(qs + j) * d;
            } else if (info.type == 20) { // IQ4_NL
                constexpr std::array<int, 16> iq4nl{
                    -127, -104, -83, -65, -49, -35, -22, -10,
                    1, 13, 25, 38, 53, 69, 89, 113};
                const float d = f16(base);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto packed = u8(base + 2 + j);
                    values[out + j] = d * iq4nl[packed & 15U];
                    values[out + j + 16] = d * iq4nl[packed >> 4U];
                }
            } else if (info.type == 39) { // MXFP4
                constexpr std::array<float, 16> fp4{
                    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                    0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
                const std::uint8_t exponent = u8(base);
                const float d = exponent == 0 ? std::ldexp(1.0F, -127)
                    : std::ldexp(1.0F, static_cast<int>(exponent) - 128);
                for (std::size_t j = 0; j < 16; ++j) {
                    const auto packed = u8(base + 1 + j);
                    values[out + j] = fp4[packed & 15U] * d;
                    values[out + j + 16] = fp4[packed >> 4U] * d;
                }
            } else if (info.type == 40) { // NVFP4: four E4M3 scales over 16-value groups.
                constexpr std::array<float, 16> fp4{
                    0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
                    0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
                for (std::size_t group = 0; group < 4; ++group) {
                    const std::uint8_t scale_bits = u8(base + group);
                    const unsigned exponent = (scale_bits >> 3U) & 0x0fU;
                    const unsigned mantissa = scale_bits & 7U;
                    float scale = (scale_bits == 0 || scale_bits == 0x7fU) ? 0.0F
                        : (exponent == 0 ? static_cast<float>(mantissa) / 512.0F
                           : std::ldexp(1.0F + static_cast<float>(mantissa) / 8.0F,
                               static_cast<int>(exponent) - 7)) * 0.5F;
                    for (std::size_t j = 0; j < 8; ++j) {
                        const auto packed = u8(base + 4 + group * 8 + j);
                        values[out + group * 16 + j] = fp4[packed & 15U] * 2.0F * scale;
                        values[out + group * 16 + j + 8] = fp4[packed >> 4U] * 2.0F * scale;
                    }
                }
            } else if (info.type == 41) { // Q1_0
                const float d = f16(base);
                for (std::size_t j = 0; j < 128; ++j)
                    values[out + j] = ((u8(base + 2 + j / 8) >> (j % 8)) & 1U) ? d : -d;
            } else if (info.type == 42) { // Q2_0
                const float d = f16(base);
                for (std::size_t j = 0; j < 64; ++j) {
                    const int q = (u8(base + 2 + j / 4) >> ((j % 4) * 2)) & 3;
                    values[out + j] = static_cast<float>(q - 1) * d;
                }
            } else if (info.type == 23) { // IQ4_XS
                constexpr std::array<int, 16> iq4nl{
                    -127, -104, -83, -65, -49, -35, -22, -10,
                    1, 13, 25, 38, 53, 69, 89, 113};
                const std::uint16_t scales_high = read_u16_le(payload, base + 2);
                for (std::size_t group = 0; group < 8; ++group) {
                    const std::uint8_t packed_scale = u8(base + 4 + group / 2);
                    const int low = (packed_scale >> ((group % 2) * 4)) & 15;
                    const int high = (scales_high >> (2 * group)) & 3;
                    const float scale = f16(base) * static_cast<float>((low | (high << 4)) - 32);
                    for (std::size_t j = 0; j < 16; ++j) {
                        const auto packed = u8(base + 8 + group * 16 + j);
                        values[out + group * 32 + j] = scale * iq4nl[packed & 15U];
                        values[out + group * 32 + j + 16] = scale * iq4nl[packed >> 4U];
                    }
                }
            } else if (info.type == 34) { // TQ1_0
                constexpr std::array<std::uint8_t, 5> pow3{1, 3, 9, 27, 81};
                std::size_t dst = out;
                const float d = f16(base + 52);
                for (const auto& [start, count] : {std::pair<std::size_t, std::size_t>{0, 32}, {32, 16}}) {
                    for (std::size_t power = 0; power < pow3.size(); ++power) {
                        for (std::size_t j = 0; j < count; ++j) {
                            const auto q = static_cast<std::uint8_t>(u8(base + start + j) * pow3[power]);
                            const int trit = (static_cast<unsigned>(q) * 3U) >> 8U;
                            values[dst++] = static_cast<float>(trit - 1) * d;
                        }
                    }
                }
                for (std::size_t power = 0; power < 4; ++power) {
                    for (std::size_t j = 0; j < 4; ++j) {
                        const auto q = static_cast<std::uint8_t>(u8(base + 48 + j) * pow3[power]);
                        const int trit = (static_cast<unsigned>(q) * 3U) >> 8U;
                        values[dst++] = static_cast<float>(trit - 1) * d;
                    }
                }
            } else if (info.type == 35) { // TQ2_0
                const float d = f16(base + 64);
                std::size_t dst = out;
                for (std::size_t start = 0; start < 64; start += 32) {
                    for (std::size_t shift = 0; shift < 8; shift += 2) {
                        for (std::size_t j = 0; j < 32; ++j) {
                            const int q = (u8(base + start + j) >> shift) & 3;
                            values[dst++] = static_cast<float>(q - 1) * d;
                        }
                    }
                }
            } else { // PTQ1_0
                constexpr std::array<std::uint8_t, 5> pow3{1, 3, 9, 27, 81};
                std::size_t dst = out;
                const float d = f16(base + 26);
                std::size_t start = 0;
                for (const std::size_t count : {32U, 16U, 8U}) {
                    for (; start + count <= 24; start += count) {
                        for (std::size_t power = 0; power < pow3.size(); ++power) {
                            for (std::size_t j = 0; j < count; ++j) {
                                const auto q = static_cast<std::uint8_t>(u8(base + start + j) * pow3[power]);
                                const int trit = (static_cast<unsigned>(q) * 3U) >> 8U;
                                values[dst++] = static_cast<float>(trit - 1) * d;
                            }
                        }
                    }
                }
                for (std::size_t power = 0; power < 4; ++power) {
                    for (std::size_t j = 0; j < 2; ++j) {
                        const auto q = static_cast<std::uint8_t>(u8(base + 24 + j) * pow3[power]);
                        const int trit = (static_cast<unsigned>(q) * 3U) >> 8U;
                        values[dst++] = static_cast<float>(trit - 1) * d;
                    }
                }
            }
        }
    } else if (info.type >= 10 && info.type <= 15) {
        const auto layout = *quant_block_layout(info.type);
        check_payload(layout.elements, layout.bytes);
        const std::size_t blocks = element_count / 256;
        for (std::size_t block = 0; block < blocks; ++block) {
            const std::size_t base = block * layout.bytes;
            const std::size_t out = block * 256;
            const float d = f16(base);
            if (info.type == 10) { // Q2_K
                const float dq = f16(base + 80), dmin = f16(base + 82);
                const std::size_t qs = base + 16;
                std::size_t is = 0;
                for (std::size_t n = 0; n < 256; n += 128) {
                    for (int shift = 0; shift < 8; shift += 2) {
                        for (std::size_t half = 0; half < 2; ++half) {
                            const auto sc = u8(base + is++);
                            const float dl = dq * (sc & 15U), ml = dmin * (sc >> 4U);
                            for (std::size_t j = 0; j < 16; ++j) {
                                const int q = (u8(qs + (n / 128) * 32 + half * 16 + j) >> shift) & 3;
                                values[out + n + (shift / 2) * 32 + half * 16 + j] = dl * q - ml;
                            }
                        }
                    }
                }
            } else if (info.type == 11) { // Q3_K
                const std::size_t hmask = base, qs = base + 32, scale_bytes = base + 96;
                std::uint32_t aux[4]{};
                for (std::size_t j = 0; j < 12; ++j)
                    reinterpret_cast<std::uint8_t*>(aux)[j] = u8(scale_bytes + j);
                constexpr std::uint32_t kmask1 = 0x03030303U, kmask2 = 0x0f0f0f0fU;
                const std::uint32_t tmp = aux[2];
                aux[2] = ((aux[0] >> 4U) & kmask2) | (((tmp >> 4U) & kmask1) << 4U);
                aux[3] = ((aux[1] >> 4U) & kmask2) | (((tmp >> 6U) & kmask1) << 4U);
                aux[0] = (aux[0] & kmask2) | (((tmp >> 0U) & kmask1) << 4U);
                aux[1] = (aux[1] & kmask2) | (((tmp >> 2U) & kmask1) << 4U);
                const auto* scales = reinterpret_cast<const std::int8_t*>(aux);
                const float dq = f16(base + 108);
                std::size_t is = 0;
                std::uint8_t mask = 1;
                for (std::size_t n = 0; n < 256; n += 128) {
                    for (int shift = 0; shift < 8; shift += 2) {
                        for (std::size_t half = 0; half < 2; ++half) {
                            const float dl = dq * (static_cast<int>(scales[is++]) - 32);
                            for (std::size_t j = 0; j < 16; ++j) {
                                const std::size_t qi = n / 128 * 32 + half * 16 + j;
                                const std::size_t hi = half * 16 + j;
                                const int low = (u8(qs + qi) >> shift) & 3;
                                const int sign = (u8(hmask + hi) & mask) ? 0 : 4;
                                values[out + n + (shift / 2) * 32 + half * 16 + j] = dl * (low - sign);
                            }
                        }
                        mask = static_cast<std::uint8_t>(mask << 1U);
                    }
                }
            } else if (info.type == 12 || info.type == 13) { // Q4_K / Q5_K
                const float dmin = f16(base + 2);
                const std::size_t scales = base + 4;
                const std::size_t qh = info.type == 13 ? base + 16 : 0;
                const std::size_t qs = info.type == 13 ? base + 48 : base + 16;
                const auto scale_min = [&](int index) {
                    std::uint8_t sc = 0, mn = 0;
                    if (index < 4) {
                        sc = u8(scales + index) & 63U;
                        mn = u8(scales + index + 4) & 63U;
                    } else {
                        sc = (u8(scales + index + 4) & 15U) | ((u8(scales + index - 4) >> 6U) << 4U);
                        mn = (u8(scales + index + 4) >> 4U) | ((u8(scales + index) >> 6U) << 4U);
                    }
                    return std::pair<std::uint8_t, std::uint8_t>{sc, mn};
                };
                std::size_t is = 0;
                std::uint8_t mask1 = 1, mask2 = 2;
                for (std::size_t n = 0; n < 256; n += 64) {
                    const auto [sc1, mn1] = scale_min(static_cast<int>(is));
                    const auto [sc2, mn2] = scale_min(static_cast<int>(is + 1));
                    for (std::size_t j = 0; j < 32; ++j) {
                        const auto packed = u8(qs + (n / 64) * 32 + j);
                        int q0 = packed & 15U, q1 = packed >> 4U;
                        if (info.type == 13) {
                            if (u8(qh + j) & mask1) q0 += 16;
                            if (u8(qh + j) & mask2) q1 += 16;
                        }
                        values[out + n + j] = d * sc1 * q0 - dmin * mn1;
                        values[out + n + 32 + j] = d * sc2 * q1 - dmin * mn2;
                    }
                    is += 2;
                    mask1 = static_cast<std::uint8_t>(mask1 << 2U);
                    mask2 = static_cast<std::uint8_t>(mask2 << 2U);
                }
            } else if (info.type == 14) { // Q6_K
                const std::size_t ql = base, qh = base + 128, scale = base + 192;
                const float d = f16(base + 208);
                for (std::size_t n = 0; n < 256; n += 128) {
                    for (std::size_t j = 0; j < 32; ++j) {
                        const auto lo0 = u8(ql + (n / 128) * 64 + j);
                        const auto lo1 = u8(ql + (n / 128) * 64 + j + 32);
                        const auto hi = u8(qh + (n / 128) * 32 + j);
                        const int q1 = static_cast<int>((lo0 & 15U) | ((hi & 3U) << 4U)) - 32;
                        const int q2 = static_cast<int>((lo1 & 15U) | (((hi >> 2U) & 3U) << 4U)) - 32;
                        const int q3 = static_cast<int>((lo0 >> 4U) | (((hi >> 4U) & 3U) << 4U)) - 32;
                        const int q4 = static_cast<int>((lo1 >> 4U) | (((hi >> 6U) & 3U) << 4U)) - 32;
                        const std::size_t si = (n / 128) * 8;
                        values[out + n + j] = d * i8(scale + si + j / 16) * q1;
                        values[out + n + 32 + j] = d * i8(scale + si + j / 16 + 2) * q2;
                        values[out + n + 64 + j] = d * i8(scale + si + j / 16 + 4) * q3;
                        values[out + n + 96 + j] = d * i8(scale + si + j / 16 + 6) * q4;
                    }
                }
            } else { // Q8_K: F32 scale, 256 signed quants, and 16 block sums.
                std::uint32_t bits = 0;
                for (unsigned int b = 0; b < 4; ++b) bits |= static_cast<std::uint32_t>(u8(base + b)) << (8U * b);
                const float scale = std::bit_cast<float>(bits);
                for (std::size_t j = 0; j < 256; ++j) values[out + j] = scale * i8(base + 4 + j);
            }
        }
    } else {
        throw GgufError("GGUF tensor type is not decodable by Ember");
    }

    if (payload.size() != *info.byte_size) {
        throw GgufError("GGUF tensor payload byte count does not match its descriptor");
    }
    if (quant_block_layout(info.type)) {
        for (const float value : values) {
            if (!std::isfinite(value)) {
                throw GgufError("GGUF quantized tensor decoded to a non-finite value");
            }
        }
    }
    return Tensor(info.dimensions, std::move(values));
}

GgufFile GgufParser::parse(std::span<const std::byte> bytes) {
    Cursor cursor(bytes);
    constexpr std::array<std::uint8_t, 4> magic{'G', 'G', 'U', 'F'};
    if (cursor.remaining() < magic.size()) throw GgufError("truncated GGUF magic");
    for (auto expected : magic) if (cursor.u8() != expected) throw GgufError("invalid GGUF magic");

    GgufFile file;
    file.version = cursor.u32();
    if (file.version != 3) throw GgufError("only little-endian GGUF v3 is supported");
    file.tensor_count = cursor.u64();
    file.metadata_count = cursor.u64();
    file.file_size = bytes.size();
    if (file.tensor_count > kMaxEntries || file.metadata_count > kMaxEntries) {
        throw GgufError("GGUF entry count exceeds safety limit");
    }
    if (file.metadata_count > static_cast<std::uint64_t>(cursor.remaining()) / 13U) {
        throw GgufError("GGUF metadata count cannot fit in remaining file");
    }

    file.metadata.reserve(static_cast<std::size_t>(file.metadata_count));
    for (std::uint64_t i = 0; i < file.metadata_count; ++i) {
        std::string key = cursor.string(kMaxKeyBytes, false);
        if (key.empty()) throw GgufError("GGUF metadata key must not be empty");
        const auto raw_type = cursor.u32();
        if (raw_type > static_cast<std::uint32_t>(GgufMetadataType::Float64)) {
            throw GgufError("unknown GGUF metadata type");
        }
        const auto value = read_value(cursor, static_cast<GgufMetadataType>(raw_type));
        if (!file.metadata.emplace(std::move(key), value).second) {
            throw GgufError("duplicate GGUF metadata key");
        }
    }

    if (const auto alignment = file.metadata.find("general.alignment"); alignment != file.metadata.end()) {
        const auto* value = std::get_if<std::uint32_t>(&alignment->second);
        if (value == nullptr) throw GgufError("general.alignment must be uint32 metadata");
        file.alignment = *value;
    }
    if (file.alignment < 8 || file.alignment > kMaxAlignment || file.alignment % 8 != 0) {
        throw GgufError("GGUF alignment must be a multiple of 8 within safety limits");
    }
    if (file.tensor_count > static_cast<std::uint64_t>(cursor.remaining()) / 32U) {
        throw GgufError("GGUF tensor descriptors cannot fit in remaining file");
    }

    file.tensors.reserve(static_cast<std::size_t>(file.tensor_count));
    std::unordered_set<std::string> names;
    names.reserve(static_cast<std::size_t>(file.tensor_count));
    for (std::uint64_t i = 0; i < file.tensor_count; ++i) {
        GgufTensorInfo info;
        info.name = cursor.string(kMaxTensorNameBytes, false);
        if (info.name.empty()) throw GgufError("GGUF tensor name must not be empty");
        if (!names.insert(info.name).second) throw GgufError("duplicate GGUF tensor name");

        const std::uint32_t dimensions = cursor.u32();
        if (dimensions == 0 || dimensions > 4) throw GgufError("GGUF tensor rank must be between 1 and 4");
        info.dimensions.reserve(dimensions);
        for (std::uint32_t d = 0; d < dimensions; ++d) {
            const std::uint64_t extent = cursor.u64();
            if (extent == 0 || extent > std::numeric_limits<std::size_t>::max()) {
                throw GgufError("GGUF tensor dimension is zero or exceeds size_t");
            }
            info.dimensions.push_back(static_cast<std::size_t>(extent));
        }
        const std::size_t elements = checked_elements(info.dimensions);
        info.type = cursor.u32();
        if (const auto layout = quant_block_layout(info.type); layout
            && info.dimensions.front() % layout->elements != 0U) {
            throw GgufError("GGUF quantized fastest tensor dimension is not divisible by its block size");
        }
        info.offset = cursor.u64();
        if (info.offset % file.alignment != 0) throw GgufError("GGUF tensor offset is misaligned");
        info.byte_size = fixed_tensor_bytes(info.type, elements);
        file.tensors.push_back(std::move(info));
    }

    file.data_start = file.tensor_count == 0
        ? cursor.position()
        : aligned(cursor.position(), file.alignment);
    if (file.data_start > bytes.size()) throw GgufError("GGUF tensor data start is outside file");
    const std::size_t data_bytes = bytes.size() - file.data_start;

    for (auto& info : file.tensors) {
        if (info.offset > data_bytes) throw GgufError("GGUF tensor offset is outside data section");
        const std::uint64_t absolute = static_cast<std::uint64_t>(file.data_start) + info.offset;
        if (absolute > bytes.size()) throw GgufError("GGUF tensor absolute offset is outside file");
        info.absolute_offset = absolute;
        if (info.byte_size) {
            if (*info.byte_size > static_cast<std::uint64_t>(bytes.size()) - absolute) {
                throw GgufError("GGUF tensor payload is truncated");
            }
        } else if (absolute == bytes.size()) {
            throw GgufError("GGUF tensor offset points past data section");
        }
    }
    return file;
}

}  // namespace ember::formats
