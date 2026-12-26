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

[[nodiscard]] std::optional<std::uint64_t> fixed_tensor_bytes(
    const std::uint32_t type,
    const std::size_t elements) {
    std::uint64_t block_elements = 1;
    std::uint64_t bytes_per_block = 0;
    switch (type) {
    case 0:  // F32
    case 26: // I32
        bytes_per_block = 4;
        break;
    case 1:  // F16
    case 25: // I16
    case 30: // BF16
        bytes_per_block = 2;
        break;
    case 24: // I8
        bytes_per_block = 1;
        break;
    case 27: // I64
    case 28: // F64
        bytes_per_block = 8;
        break;
    case 2:  // Q4_0: 32 values in 2 scale bytes plus 16 packed nibble bytes.
        block_elements = 32;
        bytes_per_block = 18;
        break;
    case 8:  // Q8_0: an F16 scale plus 32 signed bytes.
        block_elements = 32;
        bytes_per_block = 34;
        break;
    default:
        return std::nullopt;
    }

    if (elements % block_elements != 0) {
        throw GgufError("GGUF tensor element count is not divisible by its quantization block size");
    }
    const std::uint64_t block_count = static_cast<std::uint64_t>(elements / block_elements);
    if (block_count > std::numeric_limits<std::uint64_t>::max() / bytes_per_block) {
        throw GgufError("GGUF tensor byte size overflows uint64");
    }
    return block_count * bytes_per_block;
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
    if (info.type != 0 && info.type != 1 && info.type != 30 && info.type != 2 && info.type != 8) {
        throw GgufError("GGUF tensor decoding supports F32, F16, BF16, Q4_0, and Q8_0 only");
    }

    const auto payload = tensor_data(source, name);
    if (info.type == 2) {
        constexpr std::size_t block_elements = 32;
        constexpr std::size_t block_bytes = 18;
        const std::size_t element_count = checked_elements(info.dimensions);
        if (element_count % block_elements != 0
            || payload.size() != (element_count / block_elements) * block_bytes) {
            throw GgufError("GGUF Q4_0 payload size does not match its tensor dimensions");
        }

        std::vector<float> values(element_count);
        const std::size_t block_count = element_count / block_elements;
        for (std::size_t block = 0; block < block_count; ++block) {
            const std::size_t block_offset = block * block_bytes;
            const float scale = std::bit_cast<float>(
                f16_to_f32_bits(read_u16_le(payload, block_offset)));
            if (!std::isfinite(scale)) {
                throw GgufError("GGUF Q4_0 block scale must be finite");
            }
            for (std::size_t pair = 0; pair < block_elements / 2; ++pair) {
                const std::uint8_t packed = std::to_integer<std::uint8_t>(
                    payload[block_offset + 2U + pair]);
                const int low = static_cast<int>(packed & 0x0fU) - 8;
                const int high = static_cast<int>(packed >> 4U) - 8;
                values[block * block_elements + pair] = static_cast<float>(low) * scale;
                values[block * block_elements + pair + block_elements / 2] =
                    static_cast<float>(high) * scale;
            }
        }
        return Tensor(info.dimensions, std::move(values));
    }
    if (info.type == 8) {
        constexpr std::size_t block_elements = 32;
        constexpr std::size_t block_bytes = 34;
        const std::size_t element_count = checked_elements(info.dimensions);
        if (element_count % block_elements != 0
            || payload.size() != (element_count / block_elements) * block_bytes) {
            throw GgufError("GGUF Q8_0 payload size does not match its tensor dimensions");
        }
        std::vector<float> values(element_count);
        for (std::size_t block = 0; block < element_count / block_elements; ++block) {
            const std::size_t block_offset = block * block_bytes;
            const float scale = std::bit_cast<float>(
                f16_to_f32_bits(read_u16_le(payload, block_offset)));
            if (!std::isfinite(scale)) throw GgufError("GGUF Q8_0 block scale must be finite");
            for (std::size_t index = 0; index < block_elements; ++index) {
                const auto quantized = std::to_integer<std::uint8_t>(
                    payload[block_offset + 2U + index]);
                values[block * block_elements + index] =
                    static_cast<float>(std::bit_cast<std::int8_t>(quantized)) * scale;
            }
        }
        return Tensor(info.dimensions, std::move(values));
    }
    const std::size_t element_size = info.type == 0 ? 4U : 2U;
    if (payload.size() % element_size != 0) {
        throw GgufError("GGUF tensor payload byte count is not divisible by its element size");
    }

    const std::size_t element_count = checked_elements(info.dimensions);
    if (payload.size() / element_size != element_count) {
        throw GgufError("GGUF tensor payload element count does not match its dimensions");
    }

    std::vector<float> values;
    values.reserve(element_count);
    if (info.type == 0) {
        for (std::size_t offset = 0; offset < payload.size(); offset += 4U) {
            std::uint32_t bits = 0;
            for (unsigned int byte = 0; byte < 4; ++byte) {
                bits |= static_cast<std::uint32_t>(
                    std::to_integer<std::uint8_t>(payload[offset + byte])) << (byte * 8U);
            }
            values.push_back(std::bit_cast<float>(bits));
        }
    } else if (info.type == 1) {
        for (std::size_t offset = 0; offset < payload.size(); offset += 2U) {
            values.push_back(std::bit_cast<float>(f16_to_f32_bits(read_u16_le(payload, offset))));
        }
    } else {
        // GGUF BF16 payloads are the most significant 16 bits of IEEE F32.
        for (std::size_t offset = 0; offset < payload.size(); offset += 2U) {
            const std::uint32_t bits = static_cast<std::uint32_t>(read_u16_le(payload, offset)) << 16U;
            values.push_back(std::bit_cast<float>(bits));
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
        if ((info.type == 2U || info.type == 8U)
            && (info.dimensions.empty() || info.dimensions.front() % 32U != 0U)) {
            throw GgufError("GGUF quantized fastest tensor dimension must be divisible by 32");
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
