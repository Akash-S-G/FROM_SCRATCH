#pragma once
#include <cstdint>
#include <span>

namespace netproto {
enum class FrameStatus : std::uint8_t { Ok = 0, ChecksumError = 1, Truncated = 2 };

class IFrameCodec {
public:
    virtual ~IFrameCodec() = default;
    virtual FrameStatus decode_header(std::span<const std::uint8_t> bytes, std::uint32_t& out_len) const = 0;
};
}  // namespace netproto
