#pragma once
// ============================================================================
// Ascend 910B (DaVinci) Instructional Software Simulator — Single-Header C++17
// Zero external dependencies. Supports IEEE-754 binary16 / bfloat16, strict
// 910B memory hierarchy (L1/L0A/L0B/L0C/UB) accounting, 32B alignment checks,
// MTE2/MTE1/Cube/Fixpipe/Vector/MTE3 pipeline cycle modeling, RAW/sync hazard
// detection, 1 AIC : 2 AIV cross-core ring synchronization verification, and
// structured @@NPU_TRACE@@ JSON emission.
// ============================================================================

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace AscendC {

// ============================================================================
// 1. Hardware Capacity Constants & Enums (Ascend 910B)
// ============================================================================

constexpr uint32_t CAP_L1  = 512u * 1024u;  // 512 KB
constexpr uint32_t CAP_L0A = 64u  * 1024u;  //  64 KB
constexpr uint32_t CAP_L0B = 64u  * 1024u;  //  64 KB
constexpr uint32_t CAP_L0C = 256u * 1024u;  // 256 KB
constexpr uint32_t CAP_UB  = 192u * 1024u;  // 192 KB

constexpr int EVENT_ID0 = 0;
constexpr int EVENT_ID1 = 1;
constexpr int EVENT_ID2 = 2;
constexpr int EVENT_ID3 = 3;

constexpr int PIPE_ALL  = 0;
constexpr int PIPE_V    = 1;
constexpr int PIPE_MTE2 = 2;
constexpr int PIPE_MTE3 = 3;
constexpr int PIPE_FIX  = 4;
constexpr int PIPE_S    = 5;
constexpr int PIPE_MTE1 = 6;
constexpr int PIPE_M    = 7;

enum class TPosition {
    GM,
    A1,
    B1,
    A2,
    B2,
    CO1,
    VECCALC,
    VECIN,
    VECOUT
};

// In Ascend C, QuePosition aliases TPosition so VECIN/VECOUT (and A1/B1/A2/B2/CO1) work seamlessly.
using QuePosition = TPosition;

enum class HardEvent {
    MTE2_S = 0,
    MTE2_V,
    V_MTE2,
    V_MTE3,
    MTE3_V,
    MTE1_MTE2,
    MTE2_MTE1,
    M_MTE1,
    MTE1_M,
    FIX_M,
    M_FIX,
    S_V,
    V_S,
    S_MTE2,
    S_MTE3,
    MTE3_S,
    COUNT
};

enum class RoundMode {
    CAST_NONE = 0,
    CAST_RINT,
    CAST_FLOOR,
    CAST_CEIL,
    CAST_TRUNC
};

enum class QuantMode_t {
    NoQuant = 0,
    DEQF16
};

struct AscendSimError : public std::runtime_error {
    explicit AscendSimError(const std::string& msg) : std::runtime_error(msg) {}
};

// ============================================================================
// 2. IEEE-754 Exact Low-Precision Data Types (half & bfloat16_t)
// ============================================================================

namespace detail {

inline uint32_t float_to_bits(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

inline float bits_to_float(uint32_t u) noexcept {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// IEEE-754 float32 -> binary16 with exact round-half-to-even
inline uint16_t float_to_fp16_bits(float f) noexcept {
    uint32_t u = float_to_bits(f);
    uint32_t sign = (u >> 31) & 1u;
    uint32_t exp  = (u >> 23) & 0xFFu;
    uint32_t mant = u & 0x7FFFFFu;

    // Inf / NaN
    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<uint16_t>((sign << 15) | 0x7C00u);
        }
        uint16_t nan_mant = static_cast<uint16_t>(mant >> 13);
        if (nan_mant == 0u) nan_mant = 1u;
        return static_cast<uint16_t>((sign << 15) | 0x7E00u | nan_mant);
    }

    int32_t e = static_cast<int32_t>(exp) - 127;

    // Overflow before rounding
    if (e > 15) {
        return static_cast<uint16_t>((sign << 15) | 0x7C00u);
    }

    // Normal binary16 range [-14, 15]
    if (e >= -14) {
        uint32_t m_hi = mant >> 13;       // top 10 bits
        uint32_t rem  = mant & 0x1FFFu;   // lower 13 bits; halfway = 0x1000
        if (rem > 0x1000u || (rem == 0x1000u && (m_hi & 1u))) {
            ++m_hi;
            if (m_hi == 0x400u) {
                m_hi = 0u;
                ++e;
                if (e > 15) {
                    return static_cast<uint16_t>((sign << 15) | 0x7C00u);
                }
            }
        }
        return static_cast<uint16_t>((sign << 15) | (static_cast<uint32_t>(e + 15) << 10) | m_hi);
    }

    // Underflow below half of smallest subnormal (2^-25)
    if (e < -25) {
        return static_cast<uint16_t>(sign << 15);
    }

    // Subnormal binary16 range: e in [-25, -15]
    // Value = sig * 2^(e - 23) = (sig / 2^(-1 - e)) * 2^-24
    uint32_t sig   = 0x800000u | mant;
    uint32_t shift = static_cast<uint32_t>(-1 - e); // in [14, 24]
    uint32_t sub   = sig >> shift;
    uint32_t mask  = (1u << shift) - 1u;
    uint32_t half  = 1u << (shift - 1u);
    uint32_t rem   = sig & mask;

    if (rem > half || (rem == half && (sub & 1u))) {
        ++sub;
    }
    // Note: if sub == 0x400, (sign << 15) | 0x0400 is exact smallest normal (e=-14, mant=0).
    return static_cast<uint16_t>((sign << 15) | sub);
}

// IEEE-754 binary16 -> float32 (exact)
inline float fp16_bits_to_float(uint16_t h) noexcept {
    uint32_t sign = (static_cast<uint32_t>(h) >> 15) & 1u;
    uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x3FFu;

    if (exp == 0u) {
        if (mant == 0u) {
            return bits_to_float(sign << 31);
        }
        // Subnormal binary16
        int32_t e = -14;
        while ((mant & 0x400u) == 0u) {
            mant <<= 1;
            --e;
        }
        mant &= 0x3FFu;
        uint32_t f_exp = static_cast<uint32_t>(e + 127);
        return bits_to_float((sign << 31) | (f_exp << 23) | (mant << 13));
    }

    if (exp == 31u) {
        if (mant == 0u) {
            return bits_to_float((sign << 31) | 0x7F800000u);
        }
        return bits_to_float((sign << 31) | 0x7FC00000u | (mant << 13));
    }

    uint32_t f_exp = exp + 112u; // exp - 15 + 127
    return bits_to_float((sign << 31) | (f_exp << 23) | (mant << 13));
}

// IEEE-754 float32 -> bfloat16 with exact round-half-to-even
inline uint16_t float_to_bf16_bits(float f) noexcept {
    uint32_t u = float_to_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        // Quiet NaN
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

// IEEE-754 bfloat16 -> float32 (exact)
inline float bf16_bits_to_float(uint16_t b) noexcept {
    return bits_to_float(static_cast<uint32_t>(b) << 16);
}

// Deterministic IEEE-754 round-half-to-even (independent of host FE_* rounding mode)
inline double round_half_to_even(double x) noexcept {
    if (!std::isfinite(x)) return x;
    double fl = std::floor(x);
    double diff = x - fl;
    if (diff > 0.5) return fl + 1.0;
    if (diff < 0.5) return fl;
    double half_fl = fl * 0.5;
    return (std::floor(half_fl) == half_fl) ? fl : (fl + 1.0);
}

} // namespace detail

struct half {
    uint16_t bits;

    constexpr half() noexcept : bits(0) {}
    half(float f) noexcept : bits(detail::float_to_fp16_bits(f)) {}

    static constexpr half from_bits(uint16_t b) noexcept {
        half h;
        h.bits = b;
        return h;
    }

    operator float() const noexcept {
        return detail::fp16_bits_to_float(bits);
    }

    half operator+() const noexcept { return *this; }
    half operator-() const noexcept { return from_bits(static_cast<uint16_t>(bits ^ 0x8000u)); }

    half& operator+=(half rhs) noexcept { *this = half(static_cast<float>(*this) + static_cast<float>(rhs)); return *this; }
    half& operator-=(half rhs) noexcept { *this = half(static_cast<float>(*this) - static_cast<float>(rhs)); return *this; }
    half& operator*=(half rhs) noexcept { *this = half(static_cast<float>(*this) * static_cast<float>(rhs)); return *this; }
    half& operator/=(half rhs) noexcept { *this = half(static_cast<float>(*this) / static_cast<float>(rhs)); return *this; }

    friend half operator+(half a, half b) noexcept { return half(static_cast<float>(a) + static_cast<float>(b)); }
    friend half operator-(half a, half b) noexcept { return half(static_cast<float>(a) - static_cast<float>(b)); }
    friend half operator*(half a, half b) noexcept { return half(static_cast<float>(a) * static_cast<float>(b)); }
    friend half operator/(half a, half b) noexcept { return half(static_cast<float>(a) / static_cast<float>(b)); }

    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator+(half a, T b) noexcept { return static_cast<float>(a) + b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator+(T a, half b) noexcept { return a + static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator-(half a, T b) noexcept { return static_cast<float>(a) - b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator-(T a, half b) noexcept { return a - static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator*(half a, T b) noexcept { return static_cast<float>(a) * b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator*(T a, half b) noexcept { return a * static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator/(half a, T b) noexcept { return static_cast<float>(a) / b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator/(T a, half b) noexcept { return a / static_cast<float>(b); }

    friend bool operator==(half a, half b) noexcept { return static_cast<float>(a) == static_cast<float>(b); }
    friend bool operator!=(half a, half b) noexcept { return static_cast<float>(a) != static_cast<float>(b); }
    friend bool operator<(half a, half b) noexcept  { return static_cast<float>(a) < static_cast<float>(b); }
    friend bool operator<=(half a, half b) noexcept { return static_cast<float>(a) <= static_cast<float>(b); }
    friend bool operator>(half a, half b) noexcept  { return static_cast<float>(a) > static_cast<float>(b); }
    friend bool operator>=(half a, half b) noexcept { return static_cast<float>(a) >= static_cast<float>(b); }

    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator==(half a, T b) noexcept { return static_cast<float>(a) == b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator==(T a, half b) noexcept { return a == static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator!=(half a, T b) noexcept { return static_cast<float>(a) != b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator!=(T a, half b) noexcept { return a != static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<(half a, T b) noexcept  { return static_cast<float>(a) < b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<(T a, half b) noexcept  { return a < static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<=(half a, T b) noexcept { return static_cast<float>(a) <= b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<=(T a, half b) noexcept { return a <= static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>(half a, T b) noexcept  { return static_cast<float>(a) > b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>(T a, half b) noexcept  { return a > static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>=(half a, T b) noexcept { return static_cast<float>(a) >= b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>=(T a, half b) noexcept { return a >= static_cast<float>(b); }

    friend std::ostream& operator<<(std::ostream& os, half h) {
        return os << static_cast<float>(h);
    }
};

struct bfloat16_t {
    uint16_t bits;

    constexpr bfloat16_t() noexcept : bits(0) {}
    bfloat16_t(float f) noexcept : bits(detail::float_to_bf16_bits(f)) {}

    static constexpr bfloat16_t from_bits(uint16_t b) noexcept {
        bfloat16_t v;
        v.bits = b;
        return v;
    }

    operator float() const noexcept {
        return detail::bf16_bits_to_float(bits);
    }

    bfloat16_t operator+() const noexcept { return *this; }
    bfloat16_t operator-() const noexcept { return from_bits(static_cast<uint16_t>(bits ^ 0x8000u)); }

    bfloat16_t& operator+=(bfloat16_t rhs) noexcept { *this = bfloat16_t(static_cast<float>(*this) + static_cast<float>(rhs)); return *this; }
    bfloat16_t& operator-=(bfloat16_t rhs) noexcept { *this = bfloat16_t(static_cast<float>(*this) - static_cast<float>(rhs)); return *this; }
    bfloat16_t& operator*=(bfloat16_t rhs) noexcept { *this = bfloat16_t(static_cast<float>(*this) * static_cast<float>(rhs)); return *this; }
    bfloat16_t& operator/=(bfloat16_t rhs) noexcept { *this = bfloat16_t(static_cast<float>(*this) / static_cast<float>(rhs)); return *this; }

    friend bfloat16_t operator+(bfloat16_t a, bfloat16_t b) noexcept { return bfloat16_t(static_cast<float>(a) + static_cast<float>(b)); }
    friend bfloat16_t operator-(bfloat16_t a, bfloat16_t b) noexcept { return bfloat16_t(static_cast<float>(a) - static_cast<float>(b)); }
    friend bfloat16_t operator*(bfloat16_t a, bfloat16_t b) noexcept { return bfloat16_t(static_cast<float>(a) * static_cast<float>(b)); }
    friend bfloat16_t operator/(bfloat16_t a, bfloat16_t b) noexcept { return bfloat16_t(static_cast<float>(a) / static_cast<float>(b)); }

    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator+(bfloat16_t a, T b) noexcept { return static_cast<float>(a) + b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator+(T a, bfloat16_t b) noexcept { return a + static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator-(bfloat16_t a, T b) noexcept { return static_cast<float>(a) - b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator-(T a, bfloat16_t b) noexcept { return a - static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator*(bfloat16_t a, T b) noexcept { return static_cast<float>(a) * b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator*(T a, bfloat16_t b) noexcept { return a * static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator/(bfloat16_t a, T b) noexcept { return static_cast<float>(a) / b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend auto operator/(T a, bfloat16_t b) noexcept { return a / static_cast<float>(b); }

    friend bool operator==(bfloat16_t a, bfloat16_t b) noexcept { return static_cast<float>(a) == static_cast<float>(b); }
    friend bool operator!=(bfloat16_t a, bfloat16_t b) noexcept { return static_cast<float>(a) != static_cast<float>(b); }
    friend bool operator<(bfloat16_t a, bfloat16_t b) noexcept  { return static_cast<float>(a) < static_cast<float>(b); }
    friend bool operator<=(bfloat16_t a, bfloat16_t b) noexcept { return static_cast<float>(a) <= static_cast<float>(b); }
    friend bool operator>(bfloat16_t a, bfloat16_t b) noexcept  { return static_cast<float>(a) > static_cast<float>(b); }
    friend bool operator>=(bfloat16_t a, bfloat16_t b) noexcept { return static_cast<float>(a) >= static_cast<float>(b); }

    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator==(bfloat16_t a, T b) noexcept { return static_cast<float>(a) == b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator==(T a, bfloat16_t b) noexcept { return a == static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator!=(bfloat16_t a, T b) noexcept { return static_cast<float>(a) != b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator!=(T a, bfloat16_t b) noexcept { return a != static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<(bfloat16_t a, T b) noexcept  { return static_cast<float>(a) < b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<(T a, bfloat16_t b) noexcept  { return a < static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<=(bfloat16_t a, T b) noexcept { return static_cast<float>(a) <= b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator<=(T a, bfloat16_t b) noexcept { return a <= static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>(bfloat16_t a, T b) noexcept  { return static_cast<float>(a) > b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>(T a, bfloat16_t b) noexcept  { return a > static_cast<float>(b); }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>=(bfloat16_t a, T b) noexcept { return static_cast<float>(a) >= b; }
    template <typename T, std::enable_if_t<std::is_arithmetic_v<T>, int> = 0>
    friend bool operator>=(T a, bfloat16_t b) noexcept { return a >= static_cast<float>(b); }

    friend std::ostream& operator<<(std::ostream& os, bfloat16_t b) {
        return os << static_cast<float>(b);
    }
};

static_assert(sizeof(half) == 2, "AscendC::half must be 2 bytes");
static_assert(sizeof(bfloat16_t) == 2, "AscendC::bfloat16_t must be 2 bytes");

} // namespace AscendC

// ============================================================================
// 3. Internal DaVinci Simulator Runtime Engine (namespace AscendSim::internal)
// ============================================================================

namespace AscendSim {
namespace internal {

enum class Pool : int {
    L1 = 0,
    L0A = 1,
    L0B = 2,
    L0C = 3,
    UB = 4,
    GM = 5
};

enum class SimPipe : int {
    MTE2 = 0,
    MTE1 = 1,
    CUBE = 2,
    FIXPIPE = 3,
    VECTOR = 4,
    MTE3 = 5,
    SCALAR = 6,
    COUNT = 7
};

enum class CoreRole : int {
    SINGLE = 0,
    VECTOR = 1,
    AIC = 2,
    AIV = 3
};

inline Pool PosToPool(AscendC::TPosition pos) noexcept {
    switch (pos) {
        case AscendC::TPosition::A1:
        case AscendC::TPosition::B1:      return Pool::L1;
        case AscendC::TPosition::A2:      return Pool::L0A;
        case AscendC::TPosition::B2:      return Pool::L0B;
        case AscendC::TPosition::CO1:     return Pool::L0C;
        case AscendC::TPosition::VECCALC:
        case AscendC::TPosition::VECIN:
        case AscendC::TPosition::VECOUT:  return Pool::UB;
        case AscendC::TPosition::GM:      return Pool::GM;
    }
    return Pool::UB;
}

inline const char* PoolName(Pool p) noexcept {
    switch (p) {
        case Pool::L1:  return "L1";
        case Pool::L0A: return "L0A";
        case Pool::L0B: return "L0B";
        case Pool::L0C: return "L0C";
        case Pool::UB:  return "UB";
        case Pool::GM:  return "GM";
    }
    return "UB";
}

inline uint32_t PoolCapacity(Pool p) noexcept {
    switch (p) {
        case Pool::L1:  return AscendC::CAP_L1;
        case Pool::L0A: return AscendC::CAP_L0A;
        case Pool::L0B: return AscendC::CAP_L0B;
        case Pool::L0C: return AscendC::CAP_L0C;
        case Pool::UB:  return AscendC::CAP_UB;
        case Pool::GM:  return 0u;
    }
    return 0u;
}

inline const char* PipeName(SimPipe p) noexcept {
    switch (p) {
        case SimPipe::MTE2:    return "MTE2";
        case SimPipe::MTE1:    return "MTE1";
        case SimPipe::CUBE:    return "CUBE";
        case SimPipe::FIXPIPE: return "FIXPIPE";
        case SimPipe::VECTOR:  return "VECTOR";
        case SimPipe::MTE3:    return "MTE3";
        case SimPipe::SCALAR:  return "SCALAR";
        default:               return "UNKNOWN";
    }
}

inline const char* HardEventName(AscendC::HardEvent ev) noexcept {
    switch (ev) {
        case AscendC::HardEvent::MTE2_S:    return "MTE2_S";
        case AscendC::HardEvent::MTE2_V:    return "MTE2_V";
        case AscendC::HardEvent::V_MTE2:    return "V_MTE2";
        case AscendC::HardEvent::V_MTE3:    return "V_MTE3";
        case AscendC::HardEvent::MTE3_V:    return "MTE3_V";
        case AscendC::HardEvent::MTE1_MTE2: return "MTE1_MTE2";
        case AscendC::HardEvent::MTE2_MTE1: return "MTE2_MTE1";
        case AscendC::HardEvent::M_MTE1:    return "M_MTE1";
        case AscendC::HardEvent::MTE1_M:    return "MTE1_M";
        case AscendC::HardEvent::FIX_M:     return "FIX_M";
        case AscendC::HardEvent::M_FIX:     return "M_FIX";
        case AscendC::HardEvent::S_V:       return "S_V";
        case AscendC::HardEvent::V_S:       return "V_S";
        case AscendC::HardEvent::S_MTE2:    return "S_MTE2";
        case AscendC::HardEvent::S_MTE3:    return "S_MTE3";
        case AscendC::HardEvent::MTE3_S:    return "MTE3_S";
        default:                            return "UNKNOWN";
    }
}

inline uint32_t Align32(uint32_t bytes) noexcept {
    return (bytes + 31u) & ~31u;
}

struct BufferRecord {
    std::string name;
    Pool pool = Pool::UB;
    uint32_t bytes = 0; // total aligned bytes (aligned_len * count)
    uint32_t count = 1;
};

struct TraceEvent {
    std::string pipe;
    std::string op;
    uint64_t start = 0;
    uint64_t dur = 0;
    uint64_t bytes = 0;
    std::string detail;
};

struct BufferSlot {
    uint32_t id = 0;
    std::string name;
    Pool pool = Pool::UB;
    uint32_t rawBytes = 0;
    uint32_t alignedBytes = 0;
    std::vector<uint8_t> storage;

    // Pipeline RAW hazard tracking
    bool dirty_mte2_for_scalar = false;
    bool dirty_mte2_for_vec    = false;
    bool dirty_mte2_for_mte1   = false;
    bool dirty_mte1_for_m      = false;
    bool dirty_vec_for_mte3    = false;

    uint64_t mte2WriteSeq = 0;
    uint64_t mte1WriteSeq = 0;
    uint64_t vecWriteSeq  = 0;

    // Queue timing for realistic double-buffer overlap
    uint64_t readyCycle = 0;
    uint64_t freeCycle  = 0;
};

struct FlagToken {
    uint64_t seq = 0;
    uint64_t cycle = 0;
};

// Deterministic 1 AIC : 2 AIV Cross-Core Synchronization Channel
struct PairSyncChannel {
    uint32_t pairId = 0;
    std::mutex mtx;
    std::condition_variable cv;

    // Thread states: 0 = AIC, 1 = AIV0, 2 = AIV1
    bool waiting[3] = {false, false, false};
    int  waitFlag[3] = {-1, -1, -1};
    bool done[3]    = {false, false, false};
    bool deadlocked = false;

    // Queues of signal timestamps:
    // AIC -> AIV[s]
    std::map<int, std::deque<uint64_t>> aivInbox[2];
    // AIV[s] -> AIC
    std::map<int, std::deque<uint64_t>> aicInboxFrom[2];

    // Exact audit counters per flagId
    std::map<int, uint64_t> aicSetCount;
    std::map<int, uint64_t> aicWaitCount;
    std::map<int, uint64_t> aivSetCount[2];
    std::map<int, uint64_t> aivWaitCount[2];

    std::vector<std::string> errors;

    bool IsAicReady(int f) const {
        auto it0 = aicInboxFrom[0].find(f);
        auto it1 = aicInboxFrom[1].find(f);
        return it0 != aicInboxFrom[0].end() && !it0->second.empty() &&
               it1 != aicInboxFrom[1].end() && !it1->second.empty();
    }

    bool IsAivReady(int subIdx, int f) const {
        auto it = aivInbox[subIdx].find(f);
        return it != aivInbox[subIdx].end() && !it->second.empty();
    }

    // A thread is truly blocked only if it is in WaitFlag AND its target flag is NOT yet ready.
    bool IsTrulyBlocked(int tid) const {
        if (!waiting[tid] || waitFlag[tid] < 0) return false;
        if (tid == 0) return !IsAicReady(waitFlag[0]);
        return !IsAivReady(tid - 1, waitFlag[tid]);
    }

    bool IsAllStuck() const {
        return (IsTrulyBlocked(0) || done[0]) &&
               (IsTrulyBlocked(1) || done[1]) &&
               (IsTrulyBlocked(2) || done[2]);
    }

    void MarkDone(int tid) {
        std::lock_guard<std::mutex> lk(mtx);
        done[tid] = true;
        cv.notify_all();
    }

    void AicSetFlag(int flagId, uint64_t cycle) {
        std::lock_guard<std::mutex> lk(mtx);
        aicSetCount[flagId]++;
        aivInbox[0][flagId].push_back(cycle);
        aivInbox[1][flagId].push_back(cycle);
        cv.notify_all();
    }

    void AivSetFlag(int subIdx, int flagId, uint64_t cycle) {
        std::lock_guard<std::mutex> lk(mtx);
        aivSetCount[subIdx][flagId]++;
        aicInboxFrom[subIdx][flagId].push_back(cycle);
        cv.notify_all();
    }

    uint64_t AivWaitFlag(int subIdx, int flagId, uint64_t curCycle) {
        std::unique_lock<std::mutex> lk(mtx);
        aivWaitCount[subIdx][flagId]++;
        int tid = 1 + subIdx;

        while (!IsAivReady(subIdx, flagId)) {
            if (deadlocked || done[0]) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore deadlock on pair " << pairId
                    << ": AIV" << subIdx << " WaitFlag(" << flagId
                    << ") but AIC already exited without sending signal";
                errors.push_back(oss.str());
                cv.notify_all();
                return curCycle;
            }
            waiting[tid] = true;
            waitFlag[tid] = flagId;
            if (IsAllStuck()) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore deadlock on pair " << pairId
                    << ": all 3 cores blocked/exited while AIV" << subIdx
                    << " waits on flag " << flagId;
                errors.push_back(oss.str());
                waiting[tid] = false;
                waitFlag[tid] = -1;
                cv.notify_all();
                return curCycle;
            }
            auto status = cv.wait_for(lk, std::chrono::milliseconds(2000));
            waiting[tid] = false;
            waitFlag[tid] = -1;
            if (status == std::cv_status::timeout && !IsAivReady(subIdx, flagId)) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore timeout on pair " << pairId
                    << ": AIV" << subIdx << " WaitFlag(" << flagId << ") timed out";
                errors.push_back(oss.str());
                cv.notify_all();
                return curCycle;
            }
        }
        uint64_t sigCycle = aivInbox[subIdx][flagId].front();
        aivInbox[subIdx][flagId].pop_front();
        return std::max(curCycle, sigCycle + 8u);
    }

    uint64_t AicWaitFlag(int flagId, uint64_t curCycle) {
        std::unique_lock<std::mutex> lk(mtx);
        aicWaitCount[flagId]++;

        while (!IsAicReady(flagId)) {
            bool missing0 = aicInboxFrom[0][flagId].empty() && done[1];
            bool missing1 = aicInboxFrom[1][flagId].empty() && done[2];
            if (deadlocked || missing0 || missing1) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore deadlock on pair " << pairId
                    << ": AIC WaitFlag(" << flagId << ") missing release from ";
                if (missing0 && missing1) oss << "AIV0 and AIV1";
                else if (missing0) oss << "AIV0 (empty sub-core forgot CrossCoreSetFlag?)";
                else if (missing1) oss << "AIV1 (empty sub-core forgot CrossCoreSetFlag?)";
                else oss << "AIV sub-core";
                errors.push_back(oss.str());
                cv.notify_all();
                return curCycle;
            }
            waiting[0] = true;
            waitFlag[0] = flagId;
            if (IsAllStuck()) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore deadlock on pair " << pairId
                    << ": all 3 cores blocked/exited while AIC waits on flag " << flagId
                    << " (AIV0 pending=" << aicInboxFrom[0][flagId].size()
                    << ", AIV1 pending=" << aicInboxFrom[1][flagId].size() << ")";
                errors.push_back(oss.str());
                waiting[0] = false;
                waitFlag[0] = -1;
                cv.notify_all();
                return curCycle;
            }
            auto status = cv.wait_for(lk, std::chrono::milliseconds(2000));
            waiting[0] = false;
            waitFlag[0] = -1;
            if (status == std::cv_status::timeout && !IsAicReady(flagId)) {
                deadlocked = true;
                std::ostringstream oss;
                oss << "CrossCore timeout on pair " << pairId
                    << ": AIC WaitFlag(" << flagId << ") timed out";
                errors.push_back(oss.str());
                cv.notify_all();
                return curCycle;
            }
        }
        uint64_t c0 = aicInboxFrom[0][flagId].front();
        uint64_t c1 = aicInboxFrom[1][flagId].front();
        aicInboxFrom[0][flagId].pop_front();
        aicInboxFrom[1][flagId].pop_front();
        return std::max(curCycle, std::max(c0, c1) + 8u);
    }

    // Post-pair complete verification of AIC <-> 2xAIV signal/release/drain symmetry
    void Audit(std::vector<std::string>& outHazards) {
        std::lock_guard<std::mutex> lk(mtx);
        for (const auto& e : errors) {
            outHazards.push_back(e);
        }

        uint64_t totalAicSet = 0, totalAicWait = 0;
        uint64_t totalAivSet0 = 0, totalAivSet1 = 0;

        // 1) Every signal sent by AIC must be waited on by BOTH AIV0 and AIV1
        for (const auto& kv : aicSetCount) {
            int f = kv.first;
            uint64_t cnt = kv.second;
            totalAicSet += cnt;
            uint64_t w0 = aivWaitCount[0].count(f) ? aivWaitCount[0][f] : 0;
            uint64_t w1 = aivWaitCount[1].count(f) ? aivWaitCount[1][f] : 0;
            if (w0 != cnt || w1 != cnt) {
                std::ostringstream oss;
                oss << "CrossCore mismatch on pair " << pairId << " flag " << f
                    << ": AIC sent " << cnt << " times, AIV0 waited " << w0
                    << ", AIV1 waited " << w1;
                outHazards.push_back(oss.str());
            }
        }

        // 2) Every release flag sent by AIVs must match between AIV0 & AIV1 AND be drained by AIC
        std::unordered_set<int> ackFlags;
        for (const auto& kv : aivSetCount[0]) { ackFlags.insert(kv.first); totalAivSet0 += kv.second; }
        for (const auto& kv : aivSetCount[1]) { ackFlags.insert(kv.first); totalAivSet1 += kv.second; }
        for (const auto& kv : aicWaitCount)   { ackFlags.insert(kv.first); totalAicWait += kv.second; }

        for (int f : ackFlags) {
            uint64_t s0 = aivSetCount[0].count(f) ? aivSetCount[0][f] : 0;
            uint64_t s1 = aivSetCount[1].count(f) ? aivSetCount[1][f] : 0;
            uint64_t aw = aicWaitCount.count(f)   ? aicWaitCount[f]   : 0;
            if (s0 != s1) {
                std::ostringstream oss;
                oss << "CrossCore asymmetric AIV release on pair " << pairId
                    << " flag " << f << ": AIV0 released " << s0
                    << " times, AIV1 released " << s1 << " times";
                outHazards.push_back(oss.str());
            }
            uint64_t expected = std::max(s0, s1);
            if (aw < expected) {
                std::ostringstream oss;
                oss << "CrossCore undrained slot on pair " << pairId
                    << " flag " << f << ": AIVs released " << expected
                    << " times but AIC only drained (WaitFlag) " << aw << " times";
                outHazards.push_back(oss.str());
            } else if (aw > expected) {
                std::ostringstream oss;
                oss << "CrossCore over-waited slot on pair " << pairId
                    << " flag " << f << ": AIC waited " << aw
                    << " times but AIVs only released " << expected << " times";
                outHazards.push_back(oss.str());
            }
        }

        // 3) Total AIC signals must be matched by AIV slot releases (slot -> slot + SLOTS)
        if (totalAicSet > 0) {
            if (totalAivSet0 != totalAicSet || totalAivSet1 != totalAicSet) {
                std::ostringstream oss;
                oss << "CrossCore unreturned slots on pair " << pairId
                    << ": AIC issued " << totalAicSet << " slot signals, but AIV0 returned "
                    << totalAivSet0 << " and AIV1 returned " << totalAivSet1;
                outHazards.push_back(oss.str());
            }
            if (totalAicWait != totalAicSet) {
                std::ostringstream oss;
                oss << "CrossCore incomplete drain on pair " << pairId
                    << ": AIC issued " << totalAicSet << " slot signals, but only drained "
                    << totalAicWait << " releases";
                outHazards.push_back(oss.str());
            }

            // If flags follow contiguous slot pattern [0..S-1] -> [S..2S-1], also check per-slot
            if (!aicSetCount.empty() && !ackFlags.empty()) {
                int minSrc = aicSetCount.begin()->first;
                int minAck = *std::min_element(ackFlags.begin(), ackFlags.end());
                int stride = minAck - minSrc;
                if (stride > 0) {
                    for (const auto& kv : aicSetCount) {
                        int slot = kv.first;
                        int ack  = slot + stride;
                        uint64_t sent = kv.second;
                        uint64_t r0 = aivSetCount[0].count(ack) ? aivSetCount[0][ack] : 0;
                        uint64_t r1 = aivSetCount[1].count(ack) ? aivSetCount[1][ack] : 0;
                        if (r0 != sent || r1 != sent) {
                            std::ostringstream oss;
                            oss << "CrossCore slot pairing mismatch on pair " << pairId
                                << ": slot " << slot << " sent " << sent
                                << " times, expected ack flag " << ack
                                << " from both AIVs (got AIV0=" << r0 << ", AIV1=" << r1 << ")";
                            outHazards.push_back(oss.str());
                        }
                    }
                }
            }
        }
    }
};

struct CoreContext {
    CoreRole role = CoreRole::SINGLE;
    uint32_t blockIdx = 0;
    uint32_t blockNum = 1;
    uint32_t subBlockIdx = 0;
    uint32_t subBlockNum = 1;
    bool recordEvents = true;
    std::string eventPrefix;

    PairSyncChannel* pairSync = nullptr;

    // Active pool bytes (released when TPipe exits scope) & per-core peaks
    std::array<uint32_t, 5> activePoolBytes{{0, 0, 0, 0, 0}};
    std::array<uint32_t, 5> peakPoolBytes{{0, 0, 0, 0, 0}};
    std::vector<BufferRecord> buffers;
    uint32_t autoNameSeq = 0;

    // Backing buffer slots (1-based ID)
    std::vector<std::unique_ptr<BufferSlot>> slots;

    // Pipeline state
    uint64_t opSeq = 0;
    std::array<uint64_t, static_cast<size_t>(SimPipe::COUNT)> pipeClock{};
    std::array<uint64_t, 6> pipeBusy{};
    std::deque<FlagToken> eventFlags[static_cast<size_t>(AscendC::HardEvent::COUNT)][8];

    std::vector<TraceEvent> events;
    std::unordered_set<std::string> emittedHazardKeys;

    void Reset() {
        activePoolBytes.fill(0);
        peakPoolBytes.fill(0);
        buffers.clear();
        autoNameSeq = 0;
        slots.clear();
        opSeq = 0;
        pipeClock.fill(0);
        pipeBusy.fill(0);
        for (auto& arr : eventFlags) {
            for (auto& q : arr) q.clear();
        }
        events.clear();
        emittedHazardKeys.clear();
    }

    BufferSlot* GetSlot(uint32_t id) {
        if (id == 0 || id > slots.size()) return nullptr;
        return slots[id - 1].get();
    }

    uint64_t TotalCycles() const {
        uint64_t mx = 0;
        for (uint64_t c : pipeClock) mx = std::max(mx, c);
        return mx;
    }

    void AddEvent(SimPipe pipe, const std::string& op, uint64_t dur, uint64_t bytes, const std::string& detail) {
        size_t pi = static_cast<size_t>(pipe);
        uint64_t start = pipeClock[pi];
        pipeClock[pi] += dur;
        if (pi < 6) {
            pipeBusy[pi] += dur;
        }
        if (recordEvents && events.size() < 240) {
            TraceEvent ev;
            ev.pipe = PipeName(pipe);
            ev.op = op;
            ev.start = start;
            ev.dur = dur;
            ev.bytes = bytes;
            ev.detail = eventPrefix.empty() ? detail : (eventPrefix + " " + detail);
            events.push_back(std::move(ev));
        }
    }
};

class SimEngine {
public:
    static SimEngine& Instance() {
        static SimEngine eng;
        return eng;
    }

    CoreContext& CurrentCore() {
        if (tlsCore_ != nullptr) return *tlsCore_;
        return defaultCore_;
    }

    void SetThreadCore(CoreContext* ctx) {
        tlsCore_ = ctx;
    }

    void SetStrictMode(bool strict) {
        std::lock_guard<std::mutex> lk(mtx_);
        strictMode_ = strict;
    }

    void Reset() {
        std::lock_guard<std::mutex> lk(mtx_);
        defaultCore_.Reset();
        defaultCore_.role = CoreRole::SINGLE;
        defaultCore_.blockIdx = 0;
        defaultCore_.blockNum = 1;
        defaultCore_.subBlockIdx = 0;
        defaultCore_.subBlockNum = 1;
        defaultCore_.recordEvents = true;
        defaultCore_.eventPrefix.clear();
        defaultCore_.pairSync = nullptr;

        peakPoolBytes_.fill(0);
        buffers_.clear();
        recordedVectorBuffers_ = false;
        recordedAicBuffers_ = false;
        recordedAivBuffers_ = false;

        memoryOk_ = true;
        alignOk_ = true;
        syncOk_ = true;
        crosscoreOk_ = true;
        warnings_.clear();
        hazards_.clear();
        warningDedup_.clear();
        hazardDedup_.clear();

        totalCycles_ = 0;
        pipeBusy_.fill(0);
        events_.clear();
        hasLaunchedCores_ = false;
    }

    void AddWarning(const std::string& msg) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (warningDedup_.insert(msg).second && warnings_.size() < 64) {
            warnings_.push_back(msg);
        }
    }

    void AddHazard(const std::string& msg, bool isCrossCore = false) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (isCrossCore) crosscoreOk_ = false;
        else syncOk_ = false;
        if (hazardDedup_.insert(msg).second && hazards_.size() < 64) {
            hazards_.push_back(msg);
        }
    }

    void MarkAlignError(const std::string& msg) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            alignOk_ = false;
        }
        AddWarning(msg);
    }

    uint32_t AllocBufferSlots(Pool pool, uint32_t count, uint32_t rawLen, const std::string& reqName,
                              std::vector<uint32_t>& outSlotIds, std::vector<std::pair<Pool, uint32_t>>& pipeOwned) {
        CoreContext& core = CurrentCore();
        uint32_t aligned = Align32(rawLen);
        uint32_t totalBytes = aligned * count;

        std::string name = reqName;
        if (name.empty()) {
            std::ostringstream oss;
            oss << "buf_" << PoolName(pool) << "_" << core.autoNameSeq++;
            name = oss.str();
        }

        if (pool != Pool::GM) {
            size_t pi = static_cast<size_t>(pool);
            core.activePoolBytes[pi] += totalBytes;
            if (core.activePoolBytes[pi] > core.peakPoolBytes[pi]) {
                core.peakPoolBytes[pi] = core.activePoolBytes[pi];
            }
            pipeOwned.push_back({pool, totalBytes});

            uint32_t cap = PoolCapacity(pool);
            if (core.activePoolBytes[pi] > cap) {
                std::ostringstream oss;
                oss << PoolName(pool) << " capacity exceeded: used "
                    << core.activePoolBytes[pi] << " B > " << cap << " B ("
                    << (cap / 1024u) << " KB) when allocating '" << name
                    << "' (" << totalBytes << " B)";
                bool strict = false;
                {
                    std::lock_guard<std::mutex> lk(mtx_);
                    memoryOk_ = false;
                    strict = strictMode_;
                }
                AddWarning(oss.str());
                if (strict) {
                    throw AscendC::AscendSimError(oss.str());
                }
            }
        }

        BufferRecord rec;
        rec.name = name;
        rec.pool = pool;
        rec.bytes = totalBytes;
        rec.count = count;
        core.buffers.push_back(rec);

        outSlotIds.clear();
        outSlotIds.reserve(count);
        for (uint32_t i = 0; i < count; ++i) {
            auto slot = std::make_unique<BufferSlot>();
            slot->id = static_cast<uint32_t>(core.slots.size() + 1);
            slot->name = (count > 1) ? (name + "[" + std::to_string(i) + "]") : name;
            slot->pool = pool;
            slot->rawBytes = rawLen;
            slot->alignedBytes = aligned;
            // Allocate at least aligned bytes (min 32B) so DataCopyPad zero-pad never overflows
            slot->storage.assign(std::max<uint32_t>(aligned, 32u), 0u);
            uint32_t id = slot->id;
            core.slots.push_back(std::move(slot));
            outSlotIds.push_back(id);
        }
        return aligned;
    }

    void ReleasePipeAllocations(const std::vector<std::pair<Pool, uint32_t>>& pipeOwned) {
        CoreContext& core = CurrentCore();
        for (const auto& kv : pipeOwned) {
            if (kv.first != Pool::GM) {
                size_t pi = static_cast<size_t>(kv.first);
                if (core.activePoolBytes[pi] >= kv.second) {
                    core.activePoolBytes[pi] -= kv.second;
                } else {
                    core.activePoolBytes[pi] = 0;
                }
            }
        }
    }

    // ---- Pipeline Hazard & Sync Hooks ----

    void OnMte2Write(uint32_t bufId, uint64_t bytes, const std::string& op, const std::string& detail) {
        CoreContext& core = CurrentCore();
        uint64_t dur = 20u + (bytes + 63u) / 64u;
        core.AddEvent(SimPipe::MTE2, op, dur, bytes, detail);
        if (BufferSlot* s = core.GetSlot(bufId)) {
            s->mte2WriteSeq = ++core.opSeq;
            s->dirty_mte2_for_scalar = true;
            s->dirty_mte2_for_vec = true;
            s->dirty_mte2_for_mte1 = true;
        }
    }

    void OnMte1Write(uint32_t dstBufId, uint32_t srcBufId, bool srcFromQueue,
                     uint64_t bytes, const std::string& op, const std::string& detail) {
        CoreContext& core = CurrentCore();
        if (!srcFromQueue) {
            if (BufferSlot* src = core.GetSlot(srcBufId)) {
                if (src->dirty_mte2_for_mte1) {
                    std::string key = "mte2_mte1:" + std::to_string(srcBufId);
                    if (core.emittedHazardKeys.insert(key).second) {
                        AddHazard("RAW hazard: MTE1 " + op + " reading L1 buffer '" + src->name +
                                  "' after MTE2 DataCopy without SetFlag/WaitFlag<HardEvent::MTE2_MTE1>");
                    }
                }
            }
        }
        uint64_t dur = 8u + (bytes + 127u) / 128u;
        core.AddEvent(SimPipe::MTE1, op, dur, bytes, detail);
        if (BufferSlot* dst = core.GetSlot(dstBufId)) {
            dst->mte1WriteSeq = ++core.opSeq;
            dst->dirty_mte1_for_m = true;
        }
    }

    void OnScalarRead(uint32_t bufId) {
        CoreContext& core = CurrentCore();
        if (BufferSlot* s = core.GetSlot(bufId)) {
            if (s->dirty_mte2_for_scalar) {
                std::string key = "mte2_s:" + std::to_string(bufId);
                if (core.emittedHazardKeys.insert(key).second) {
                    AddHazard("RAW hazard: Scalar read (GetValue) on buffer '" + s->name +
                              "' after MTE2 DataCopy without SetFlag/WaitFlag<HardEvent::MTE2_S>");
                }
            }
        }
    }

    void CheckVectorInput(uint32_t bufId, bool fromQueue, const char* opName) {
        if (fromQueue) return; // TQue EnQue/DeQue provides implicit MTE2_V sync
        CoreContext& core = CurrentCore();
        if (BufferSlot* s = core.GetSlot(bufId)) {
            if (s->dirty_mte2_for_vec) {
                std::string key = std::string("mte2_v:") + std::to_string(bufId) + ":" + opName;
                if (core.emittedHazardKeys.insert(key).second) {
                    AddHazard("RAW hazard: Vector op '" + std::string(opName) + "' reading TBuf '" +
                              s->name + "' after MTE2 DataCopy without SetFlag/WaitFlag<HardEvent::MTE2_V>");
                }
            }
        }
    }

    void OnVectorOp(uint32_t dstBufId, uint64_t bytes, const char* opName, uint64_t extraLat = 0) {
        CoreContext& core = CurrentCore();
        uint64_t dur = 6u + extraLat + (bytes + 255u) / 256u;
        std::string detail = opName;
        if (BufferSlot* dst = core.GetSlot(dstBufId)) {
            detail = std::string(opName) + " -> " + dst->name;
            dst->vecWriteSeq = ++core.opSeq;
            dst->dirty_vec_for_mte3 = true;
            // Overwriting via Vector clears stale MTE2-to-S/V flags
            dst->dirty_mte2_for_scalar = false;
            dst->dirty_mte2_for_vec = false;
        }
        core.AddEvent(SimPipe::VECTOR, opName, dur, bytes, detail);
    }

    void OnMte3Read(uint32_t srcBufId, bool srcFromQueue, uint64_t bytes,
                    const std::string& op, const std::string& detail) {
        CoreContext& core = CurrentCore();
        if (!srcFromQueue) {
            if (BufferSlot* src = core.GetSlot(srcBufId)) {
                if (src->dirty_vec_for_mte3) {
                    std::string key = "v_mte3:" + std::to_string(srcBufId);
                    if (core.emittedHazardKeys.insert(key).second) {
                        AddHazard("RAW hazard: MTE3 " + op + " reading TBuf '" + src->name +
                                  "' after Vector write without SetFlag/WaitFlag<HardEvent::V_MTE3>");
                    }
                }
            }
        }
        uint64_t dur = 20u + (bytes + 63u) / 64u;
        core.AddEvent(SimPipe::MTE3, op, dur, bytes, detail);
    }

    void OnCubeMmad(uint32_t c0Id, uint32_t a0Id, bool a0FromQueue, uint32_t b0Id, bool b0FromQueue,
                    uint32_t m, uint32_t n, uint32_t k, uint64_t bytes) {
        CoreContext& core = CurrentCore();
        auto checkL0 = [&](uint32_t id, bool fq, const char* tag) {
            if (fq) return;
            if (BufferSlot* s = core.GetSlot(id)) {
                if (s->dirty_mte1_for_m) {
                    std::string key = std::string("mte1_m:") + std::to_string(id);
                    if (core.emittedHazardKeys.insert(key).second) {
                        AddHazard("RAW hazard: Cube Mmad reading " + std::string(tag) + " buffer '" +
                                  s->name + "' after MTE1 copy without SetFlag/WaitFlag<HardEvent::MTE1_M>");
                    }
                }
            }
        };
        checkL0(a0Id, a0FromQueue, "L0A");
        checkL0(b0Id, b0FromQueue, "L0B");

        uint64_t macs = static_cast<uint64_t>(m) * n * k;
        uint64_t dur = 12u + std::max<uint64_t>(16u, (macs + 8191u) / 8192u);
        std::ostringstream oss;
        oss << "M=" << m << " N=" << n << " K=" << k;
        core.AddEvent(SimPipe::CUBE, "Mmad", dur, bytes, oss.str());
        (void)c0Id;
    }

    void OnFixpipe(uint32_t c0Id, uint32_t m, uint32_t n, uint64_t outBytes, AscendC::QuantMode_t qmode) {
        CoreContext& core = CurrentCore();
        // On 910B, L0C -> Fixpipe hardware FIFO implicitly orders Cube -> Fixpipe
        core.pipeClock[static_cast<size_t>(SimPipe::FIXPIPE)] =
            std::max(core.pipeClock[static_cast<size_t>(SimPipe::FIXPIPE)],
                     core.pipeClock[static_cast<size_t>(SimPipe::CUBE)]);
        uint64_t dur = 15u + (outBytes + 63u) / 64u;
        std::ostringstream oss;
        oss << "L0C -> GM (" << m << "x" << n << ", "
            << (qmode == AscendC::QuantMode_t::DEQF16 ? "DEQF16" : "NoQuant") << ")";
        core.AddEvent(SimPipe::FIXPIPE, "Fixpipe", dur, outBytes, oss.str());
        (void)c0Id;
    }

    void OnQueueAlloc(AscendC::QuePosition pos, uint32_t bufId) {
        CoreContext& core = CurrentCore();
        BufferSlot* s = core.GetSlot(bufId);
        if (!s) return;
        SimPipe producer = SimPipe::MTE2;
        if (pos == AscendC::TPosition::VECOUT) producer = SimPipe::VECTOR;
        else if (pos == AscendC::TPosition::A2 || pos == AscendC::TPosition::B2) producer = SimPipe::MTE1;
        else if (pos == AscendC::TPosition::CO1) producer = SimPipe::CUBE;
        size_t pi = static_cast<size_t>(producer);
        core.pipeClock[pi] = std::max(core.pipeClock[pi], s->freeCycle);
    }

    void OnQueueEnQue(AscendC::QuePosition pos, uint32_t bufId) {
        CoreContext& core = CurrentCore();
        BufferSlot* s = core.GetSlot(bufId);
        if (!s) return;
        if (pos == AscendC::TPosition::VECIN || pos == AscendC::TPosition::A1 || pos == AscendC::TPosition::B1) {
            s->readyCycle = core.pipeClock[static_cast<size_t>(SimPipe::MTE2)];
        } else if (pos == AscendC::TPosition::VECOUT) {
            s->readyCycle = core.pipeClock[static_cast<size_t>(SimPipe::VECTOR)];
            s->dirty_vec_for_mte3 = false;
        } else if (pos == AscendC::TPosition::A2 || pos == AscendC::TPosition::B2) {
            s->readyCycle = core.pipeClock[static_cast<size_t>(SimPipe::MTE1)];
        } else if (pos == AscendC::TPosition::CO1) {
            s->readyCycle = core.pipeClock[static_cast<size_t>(SimPipe::CUBE)];
        }
    }

    void OnQueueDeQue(AscendC::QuePosition pos, uint32_t bufId) {
        CoreContext& core = CurrentCore();
        BufferSlot* s = core.GetSlot(bufId);
        if (!s) return;
        if (pos == AscendC::TPosition::VECIN) {
            size_t vi = static_cast<size_t>(SimPipe::VECTOR);
            core.pipeClock[vi] = std::max(core.pipeClock[vi], s->readyCycle);
            s->dirty_mte2_for_vec = false; // Implicit MTE2_V sync
        } else if (pos == AscendC::TPosition::VECOUT) {
            size_t mi = static_cast<size_t>(SimPipe::MTE3);
            core.pipeClock[mi] = std::max(core.pipeClock[mi], s->readyCycle);
            s->dirty_vec_for_mte3 = false; // Implicit V_MTE3 sync
        } else if (pos == AscendC::TPosition::A1 || pos == AscendC::TPosition::B1) {
            size_t mi = static_cast<size_t>(SimPipe::MTE1);
            core.pipeClock[mi] = std::max(core.pipeClock[mi], s->readyCycle);
            s->dirty_mte2_for_mte1 = false;
        } else if (pos == AscendC::TPosition::A2 || pos == AscendC::TPosition::B2) {
            size_t ci = static_cast<size_t>(SimPipe::CUBE);
            core.pipeClock[ci] = std::max(core.pipeClock[ci], s->readyCycle);
            s->dirty_mte1_for_m = false;
        } else if (pos == AscendC::TPosition::CO1) {
            size_t fi = static_cast<size_t>(SimPipe::FIXPIPE);
            core.pipeClock[fi] = std::max(core.pipeClock[fi], s->readyCycle);
        }
    }

    void OnQueueFree(AscendC::QuePosition pos, uint32_t bufId) {
        CoreContext& core = CurrentCore();
        BufferSlot* s = core.GetSlot(bufId);
        if (!s) return;
        SimPipe consumer = SimPipe::VECTOR;
        if (pos == AscendC::TPosition::VECOUT) consumer = SimPipe::MTE3;
        else if (pos == AscendC::TPosition::A1 || pos == AscendC::TPosition::B1) consumer = SimPipe::MTE1;
        else if (pos == AscendC::TPosition::A2 || pos == AscendC::TPosition::B2) consumer = SimPipe::CUBE;
        else if (pos == AscendC::TPosition::CO1) consumer = SimPipe::FIXPIPE;
        s->freeCycle = core.pipeClock[static_cast<size_t>(consumer)];
    }

    void SetFlag(AscendC::HardEvent ev, int id) {
        CoreContext& core = CurrentCore();
        if (id < 0 || id >= 8) {
            AddHazard("Invalid event ID in SetFlag: " + std::to_string(id));
            return;
        }
        SimPipe srcPipe = EventSrcPipe(ev);
        FlagToken tok;
        tok.seq = core.opSeq;
        tok.cycle = core.pipeClock[static_cast<size_t>(srcPipe)];
        core.eventFlags[static_cast<size_t>(ev)][id].push_back(tok);
    }

    void WaitFlag(AscendC::HardEvent ev, int id) {
        CoreContext& core = CurrentCore();
        if (id < 0 || id >= 8) {
            AddHazard("Invalid event ID in WaitFlag: " + std::to_string(id));
            return;
        }
        auto& q = core.eventFlags[static_cast<size_t>(ev)][id];
        if (q.empty()) {
            AddHazard(std::string("Sync hazard: WaitFlag<HardEvent::") + HardEventName(ev) +
                      ">(" + std::to_string(id) + ") called without matching SetFlag");
            return;
        }
        FlagToken tok = q.front();
        q.pop_front();

        SimPipe dstPipe = EventDstPipe(ev);
        size_t di = static_cast<size_t>(dstPipe);
        core.pipeClock[di] = std::max(core.pipeClock[di], tok.cycle);

        // Clear corresponding RAW dirty flags for writes issued <= tok.seq
        for (auto& slotPtr : core.slots) {
            BufferSlot& s = *slotPtr;
            switch (ev) {
                case AscendC::HardEvent::MTE2_S:
                    if (s.mte2WriteSeq <= tok.seq) s.dirty_mte2_for_scalar = false;
                    break;
                case AscendC::HardEvent::MTE2_V:
                    if (s.mte2WriteSeq <= tok.seq) s.dirty_mte2_for_vec = false;
                    break;
                case AscendC::HardEvent::MTE2_MTE1:
                    if (s.mte2WriteSeq <= tok.seq) s.dirty_mte2_for_mte1 = false;
                    break;
                case AscendC::HardEvent::MTE1_M:
                    if (s.mte1WriteSeq <= tok.seq) s.dirty_mte1_for_m = false;
                    break;
                case AscendC::HardEvent::V_MTE3:
                    if (s.vecWriteSeq <= tok.seq) s.dirty_vec_for_mte3 = false;
                    break;
                default:
                    break;
            }
        }
    }

    void PipeBarrier(int pipe) {
        CoreContext& core = CurrentCore();
        if (pipe == AscendC::PIPE_ALL) {
            uint64_t mx = core.TotalCycles();
            for (auto& c : core.pipeClock) c = mx;
            for (auto& slotPtr : core.slots) {
                slotPtr->dirty_mte2_for_scalar = false;
                slotPtr->dirty_mte2_for_vec = false;
                slotPtr->dirty_mte2_for_mte1 = false;
                slotPtr->dirty_mte1_for_m = false;
                slotPtr->dirty_vec_for_mte3 = false;
            }
        } else {
            SimPipe sp = MapPipeConst(pipe);
            core.pipeClock[static_cast<size_t>(sp)] += 4u;
        }
    }

    void CrossCoreSetFlag(int mode, int pipe, int flagId) {
        (void)mode;
        CoreContext& core = CurrentCore();
        if (!core.pairSync) {
            AddHazard("CrossCoreSetFlag called outside LaunchMixAicAiv", true);
            return;
        }
        SimPipe sp = MapPipeConst(pipe);
        uint64_t cyc = core.pipeClock[static_cast<size_t>(sp)];
        if (core.role == CoreRole::AIC) {
            core.pairSync->AicSetFlag(flagId, cyc);
        } else if (core.role == CoreRole::AIV) {
            core.pairSync->AivSetFlag(static_cast<int>(core.subBlockIdx), flagId, cyc);
        }
    }

    void CrossCoreWaitFlag(int mode, int flagId) {
        (void)mode;
        CoreContext& core = CurrentCore();
        if (!core.pairSync) {
            AddHazard("CrossCoreWaitFlag called outside LaunchMixAicAiv", true);
            return;
        }
        if (core.role == CoreRole::AIC) {
            uint64_t cur = core.TotalCycles();
            uint64_t nxt = core.pairSync->AicWaitFlag(flagId, cur);
            core.pipeClock[static_cast<size_t>(SimPipe::MTE2)] =
                std::max(core.pipeClock[static_cast<size_t>(SimPipe::MTE2)], nxt);
            core.pipeClock[static_cast<size_t>(SimPipe::FIXPIPE)] =
                std::max(core.pipeClock[static_cast<size_t>(SimPipe::FIXPIPE)], nxt);
        } else if (core.role == CoreRole::AIV) {
            uint64_t cur = core.TotalCycles();
            uint64_t nxt = core.pairSync->AivWaitFlag(static_cast<int>(core.subBlockIdx), flagId, cur);
            core.pipeClock[static_cast<size_t>(SimPipe::MTE2)] =
                std::max(core.pipeClock[static_cast<size_t>(SimPipe::MTE2)], nxt);
            core.pipeClock[static_cast<size_t>(SimPipe::VECTOR)] =
                std::max(core.pipeClock[static_cast<size_t>(SimPipe::VECTOR)], nxt);
        }
    }

    // ---- Core Launchers ----

    template <typename Fn>
    void LaunchVector(uint32_t blocks, Fn&& kernel) {
        hasLaunchedCores_ = true;
        uint64_t maxBlockTotal = 0;
        std::array<uint64_t, 6> bestBusy{};

        for (uint32_t b = 0; b < blocks; ++b) {
            CoreContext core;
            core.role = CoreRole::VECTOR;
            core.blockIdx = b;
            core.blockNum = blocks;
            core.subBlockIdx = 0;
            core.subBlockNum = 1;
            core.recordEvents = (b == 0);

            CoreContext* prev = tlsCore_;
            tlsCore_ = &core;
            try {
                kernel();
            } catch (...) {
                tlsCore_ = prev;
                throw;
            }
            tlsCore_ = prev;

            std::lock_guard<std::mutex> lk(mtx_);
            for (size_t p = 0; p < 5; ++p) {
                peakPoolBytes_[p] = std::max(peakPoolBytes_[p], core.peakPoolBytes[p]);
            }
            if (!recordedVectorBuffers_ && !core.buffers.empty()) {
                for (const auto& br : core.buffers) buffers_.push_back(br);
                recordedVectorBuffers_ = true;
            }
            uint64_t tot = core.TotalCycles();
            if (tot >= maxBlockTotal) {
                maxBlockTotal = tot;
                bestBusy = core.pipeBusy;
            }
            if (b == 0) {
                for (const auto& ev : core.events) {
                    if (events_.size() < 160) events_.push_back(ev);
                }
            }
        }

        std::lock_guard<std::mutex> lk(mtx_);
        totalCycles_ = std::max(totalCycles_, maxBlockTotal);
        for (size_t i = 0; i < 6; ++i) {
            pipeBusy_[i] = std::max(pipeBusy_[i], bestBusy[i]);
        }
    }

    template <typename AicFn, typename AivFn>
    void LaunchMixAicAiv(uint32_t aicBlocks, AicFn&& aic, AivFn&& aiv) {
        hasLaunchedCores_ = true;
        uint64_t maxPairTotal = 0;
        std::array<uint64_t, 6> bestBusy{};

        for (uint32_t b = 0; b < aicBlocks; ++b) {
            PairSyncChannel sync;
            sync.pairId = b;

            CoreContext aicCore, aiv0Core, aiv1Core;
            auto initCore = [&](CoreContext& c, CoreRole role, uint32_t subIdx, uint32_t subNum, const char* pref) {
                c.role = role;
                c.blockIdx = b;
                c.blockNum = aicBlocks;
                c.subBlockIdx = subIdx;
                c.subBlockNum = subNum;
                c.recordEvents = (b == 0);
                c.eventPrefix = pref;
                c.pairSync = &sync;
            };
            initCore(aicCore,  CoreRole::AIC, 0, 1, "[AIC]");
            initCore(aiv0Core, CoreRole::AIV, 0, 2, "[AIV0]");
            initCore(aiv1Core, CoreRole::AIV, 1, 2, "[AIV1]");

            std::exception_ptr exAic = nullptr, ex0 = nullptr, ex1 = nullptr;

            std::thread t0([&]() {
                tlsCore_ = &aiv0Core;
                try { aiv(); } catch (...) { ex0 = std::current_exception(); }
                tlsCore_ = nullptr;
                sync.MarkDone(1);
            });
            std::thread t1([&]() {
                tlsCore_ = &aiv1Core;
                try { aiv(); } catch (...) { ex1 = std::current_exception(); }
                tlsCore_ = nullptr;
                sync.MarkDone(2);
            });

            CoreContext* prev = tlsCore_;
            tlsCore_ = &aicCore;
            try { aic(); } catch (...) { exAic = std::current_exception(); }
            tlsCore_ = prev;
            sync.MarkDone(0);

            t0.join();
            t1.join();

            if (exAic) std::rethrow_exception(exAic);
            if (ex0)   std::rethrow_exception(ex0);
            if (ex1)   std::rethrow_exception(ex1);

            std::vector<std::string> pairHazards;
            sync.Audit(pairHazards);
            for (const auto& h : pairHazards) {
                AddHazard(h, true);
            }

            std::lock_guard<std::mutex> lk(mtx_);
            for (size_t p = 0; p < 5; ++p) {
                peakPoolBytes_[p] = std::max(peakPoolBytes_[p], aicCore.peakPoolBytes[p]);
                peakPoolBytes_[p] = std::max(peakPoolBytes_[p], aiv0Core.peakPoolBytes[p]);
                peakPoolBytes_[p] = std::max(peakPoolBytes_[p], aiv1Core.peakPoolBytes[p]);
            }
            if (!recordedAicBuffers_ && !aicCore.buffers.empty()) {
                for (const auto& br : aicCore.buffers) buffers_.push_back(br);
                recordedAicBuffers_ = true;
            }
            if (!recordedAivBuffers_ && !aiv0Core.buffers.empty()) {
                for (const auto& br : aiv0Core.buffers) buffers_.push_back(br);
                recordedAivBuffers_ = true;
            }

            uint64_t pairTot = std::max({aicCore.TotalCycles(), aiv0Core.TotalCycles(), aiv1Core.TotalCycles()});
            std::array<uint64_t, 6> pairBusy{};
            for (size_t i = 0; i < 6; ++i) {
                pairBusy[i] = aicCore.pipeBusy[i] + std::max(aiv0Core.pipeBusy[i], aiv1Core.pipeBusy[i]);
            }
            if (pairTot >= maxPairTotal) {
                maxPairTotal = pairTot;
                bestBusy = pairBusy;
            }

            if (b == 0) {
                std::vector<TraceEvent> merged;
                merged.reserve(aicCore.events.size() + aiv0Core.events.size() + aiv1Core.events.size());
                merged.insert(merged.end(), aicCore.events.begin(), aicCore.events.end());
                merged.insert(merged.end(), aiv0Core.events.begin(), aiv0Core.events.end());
                merged.insert(merged.end(), aiv1Core.events.begin(), aiv1Core.events.end());
                std::stable_sort(merged.begin(), merged.end(),
                                 [](const TraceEvent& x, const TraceEvent& y) { return x.start < y.start; });
                for (const auto& ev : merged) {
                    if (events_.size() < 160) events_.push_back(ev);
                }
            }
        }

        std::lock_guard<std::mutex> lk(mtx_);
        totalCycles_ = std::max(totalCycles_, maxPairTotal);
        for (size_t i = 0; i < 6; ++i) {
            pipeBusy_[i] = std::max(pipeBusy_[i], bestBusy[i]);
        }
    }

    bool AllChecksPassed() {
        std::lock_guard<std::mutex> lk(mtx_);
        return memoryOk_ && alignOk_ && syncOk_ && crosscoreOk_;
    }

    std::string BuildTraceJSON() {
        std::lock_guard<std::mutex> lk(mtx_);

        std::array<uint32_t, 5> used = peakPoolBytes_;
        std::vector<BufferRecord> bufs = buffers_;
        uint64_t totCyc = totalCycles_;
        std::array<uint64_t, 6> busy = pipeBusy_;
        std::vector<TraceEvent> evs = events_;

        // Merge standalone single-core activity (if user called TPipe/ops directly in main())
        for (size_t p = 0; p < 5; ++p) {
            used[p] = std::max(used[p], defaultCore_.peakPoolBytes[p]);
        }
        if (!hasLaunchedCores_) {
            bufs = defaultCore_.buffers;
            totCyc = defaultCore_.TotalCycles();
            busy = defaultCore_.pipeBusy;
            evs.clear();
            for (const auto& ev : defaultCore_.events) {
                if (evs.size() < 160) evs.push_back(ev);
            }
        } else {
            totCyc = std::max(totCyc, defaultCore_.TotalCycles());
        }

        std::ostringstream os;
        os << "{\"arch\":\"Ascend 910B (Simulated)\",\"memory\":{"
           << "\"L1\":{\"used\":" << used[0] << ",\"cap\":" << AscendC::CAP_L1 << "},"
           << "\"L0A\":{\"used\":" << used[1] << ",\"cap\":" << AscendC::CAP_L0A << "},"
           << "\"L0B\":{\"used\":" << used[2] << ",\"cap\":" << AscendC::CAP_L0B << "},"
           << "\"L0C\":{\"used\":" << used[3] << ",\"cap\":" << AscendC::CAP_L0C << "},"
           << "\"UB\":{\"used\":" << used[4] << ",\"cap\":" << AscendC::CAP_UB << "},"
           << "\"buffers\":[";
        for (size_t i = 0; i < bufs.size(); ++i) {
            if (i > 0) os << ",";
            os << "{\"name\":\"" << EscapeJSON(bufs[i].name)
               << "\",\"pool\":\"" << PoolName(bufs[i].pool)
               << "\",\"bytes\":" << bufs[i].bytes
               << ",\"count\":" << bufs[i].count << "}";
        }
        os << "]},\"checks\":{"
           << "\"memory_ok\":" << (memoryOk_ ? "true" : "false") << ","
           << "\"align_ok\":" << (alignOk_ ? "true" : "false") << ","
           << "\"sync_ok\":" << (syncOk_ ? "true" : "false") << ","
           << "\"crosscore_ok\":" << (crosscoreOk_ ? "true" : "false")
           << "},\"warnings\":[";
        for (size_t i = 0; i < warnings_.size(); ++i) {
            if (i > 0) os << ",";
            os << "\"" << EscapeJSON(warnings_[i]) << "\"";
        }
        os << "],\"hazards\":[";
        for (size_t i = 0; i < hazards_.size(); ++i) {
            if (i > 0) os << ",";
            os << "\"" << EscapeJSON(hazards_[i]) << "\"";
        }
        os << "],\"cycles\":{"
           << "\"total\":" << totCyc << ","
           << "\"mte2\":" << busy[0] << ","
           << "\"mte1\":" << busy[1] << ","
           << "\"cube\":" << busy[2] << ","
           << "\"fixpipe\":" << busy[3] << ","
           << "\"vector\":" << busy[4] << ","
           << "\"mte3\":" << busy[5]
           << "},\"events\":[";
        size_t limit = std::min<size_t>(evs.size(), 160u);
        for (size_t i = 0; i < limit; ++i) {
            if (i > 0) os << ",";
            os << "{\"pipe\":\"" << EscapeJSON(evs[i].pipe)
               << "\",\"op\":\"" << EscapeJSON(evs[i].op)
               << "\",\"start\":" << evs[i].start
               << ",\"dur\":" << evs[i].dur
               << ",\"bytes\":" << evs[i].bytes
               << ",\"detail\":\"" << EscapeJSON(evs[i].detail) << "\"}";
        }
        os << "]}";
        return os.str();
    }

private:
    SimEngine() = default;

    static SimPipe MapPipeConst(int p) noexcept {
        switch (p) {
            case AscendC::PIPE_V:    return SimPipe::VECTOR;
            case AscendC::PIPE_MTE2: return SimPipe::MTE2;
            case AscendC::PIPE_MTE3: return SimPipe::MTE3;
            case AscendC::PIPE_FIX:  return SimPipe::FIXPIPE;
            case AscendC::PIPE_S:    return SimPipe::SCALAR;
            case AscendC::PIPE_MTE1: return SimPipe::MTE1;
            case AscendC::PIPE_M:    return SimPipe::CUBE;
            default:                 return SimPipe::VECTOR;
        }
    }

    static SimPipe EventSrcPipe(AscendC::HardEvent ev) noexcept {
        switch (ev) {
            case AscendC::HardEvent::MTE2_S:
            case AscendC::HardEvent::MTE2_V:
            case AscendC::HardEvent::MTE2_MTE1: return SimPipe::MTE2;
            case AscendC::HardEvent::V_MTE2:
            case AscendC::HardEvent::V_MTE3:
            case AscendC::HardEvent::V_S:       return SimPipe::VECTOR;
            case AscendC::HardEvent::MTE3_V:
            case AscendC::HardEvent::MTE3_S:    return SimPipe::MTE3;
            case AscendC::HardEvent::MTE1_MTE2:
            case AscendC::HardEvent::MTE1_M:    return SimPipe::MTE1;
            case AscendC::HardEvent::M_MTE1:
            case AscendC::HardEvent::M_FIX:     return SimPipe::CUBE;
            case AscendC::HardEvent::FIX_M:     return SimPipe::FIXPIPE;
            case AscendC::HardEvent::S_V:
            case AscendC::HardEvent::S_MTE2:
            case AscendC::HardEvent::S_MTE3:    return SimPipe::SCALAR;
            default:                            return SimPipe::SCALAR;
        }
    }

    static SimPipe EventDstPipe(AscendC::HardEvent ev) noexcept {
        switch (ev) {
            case AscendC::HardEvent::MTE2_S:
            case AscendC::HardEvent::V_S:
            case AscendC::HardEvent::MTE3_S:    return SimPipe::SCALAR;
            case AscendC::HardEvent::MTE2_V:
            case AscendC::HardEvent::MTE3_V:
            case AscendC::HardEvent::S_V:       return SimPipe::VECTOR;
            case AscendC::HardEvent::V_MTE2:
            case AscendC::HardEvent::MTE1_MTE2:
            case AscendC::HardEvent::S_MTE2:    return SimPipe::MTE2;
            case AscendC::HardEvent::V_MTE3:
            case AscendC::HardEvent::S_MTE3:    return SimPipe::MTE3;
            case AscendC::HardEvent::MTE2_MTE1:
            case AscendC::HardEvent::M_MTE1:    return SimPipe::MTE1;
            case AscendC::HardEvent::MTE1_M:
            case AscendC::HardEvent::FIX_M:     return SimPipe::CUBE;
            case AscendC::HardEvent::M_FIX:     return SimPipe::FIXPIPE;
            default:                            return SimPipe::VECTOR;
        }
    }

    static std::string EscapeJSON(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '\"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b";  break;
                case '\f': out += "\\f";  break;
                case '\n': out += "\\n";  break;
                case '\r': out += "\\r";  break;
                case '\t': out += "\\t";  break;
                default:
                    if (c < 0x20u) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
            }
        }
        return out;
    }

    static inline thread_local CoreContext* tlsCore_ = nullptr;
    CoreContext defaultCore_;

    std::mutex mtx_;
    bool strictMode_ = false;
    bool hasLaunchedCores_ = false;

    std::array<uint32_t, 5> peakPoolBytes_{{0, 0, 0, 0, 0}};
    std::vector<BufferRecord> buffers_;
    bool recordedVectorBuffers_ = false;
    bool recordedAicBuffers_ = false;
    bool recordedAivBuffers_ = false;

    bool memoryOk_ = true;
    bool alignOk_ = true;
    bool syncOk_ = true;
    bool crosscoreOk_ = true;
    std::vector<std::string> warnings_;
    std::vector<std::string> hazards_;
    std::unordered_set<std::string> warningDedup_;
    std::unordered_set<std::string> hazardDedup_;

    uint64_t totalCycles_ = 0;
    std::array<uint64_t, 6> pipeBusy_{};
    std::vector<TraceEvent> events_;
};

} // namespace internal

// Public AscendSim Control API
inline void Reset() {
    internal::SimEngine::Instance().Reset();
}

inline void SetStrictMode(bool strict) {
    internal::SimEngine::Instance().SetStrictMode(strict);
}

template <typename Fn>
inline void LaunchVector(uint32_t blocks, Fn&& kernel) {
    internal::SimEngine::Instance().LaunchVector(blocks, std::forward<Fn>(kernel));
}

template <typename AicFn, typename AivFn>
inline void LaunchMixAicAiv(uint32_t aicBlocks, AicFn&& aic, AivFn&& aiv) {
    internal::SimEngine::Instance().LaunchMixAicAiv(aicBlocks, std::forward<AicFn>(aic), std::forward<AivFn>(aiv));
}

inline bool AllChecksPassed() {
    return internal::SimEngine::Instance().AllChecksPassed();
}

inline void EmitTraceJSON() {
    std::cout << "@@NPU_TRACE@@" << internal::SimEngine::Instance().BuildTraceJSON() << std::endl;
}

} // namespace AscendSim

// ============================================================================
// 4. Ascend C Storage, Pipeline, Compute & Sync API (namespace AscendC)
// ============================================================================

namespace AscendC {

// ---- GlobalTensor<T> ----

template <typename T>
class GlobalTensor {
public:
    GlobalTensor() = default;

    void SetGlobalBuffer(T* ptr, uint64_t len) noexcept {
        ptr_ = ptr;
        len_ = len;
    }

    void SetGlobalBuffer(const T* ptr, uint64_t len) noexcept {
        ptr_ = const_cast<T*>(ptr);
        len_ = len;
    }

    GlobalTensor<T> operator[](uint64_t off) const noexcept {
        GlobalTensor<T> view;
        view.ptr_ = (ptr_ != nullptr) ? (ptr_ + off) : nullptr;
        view.len_ = (off < len_) ? (len_ - off) : 0u;
        return view;
    }

    T GetValue(uint64_t i) const {
        if (!ptr_ || (len_ > 0 && i >= len_)) {
            AscendSim::internal::SimEngine::Instance().AddWarning(
                "GlobalTensor::GetValue out-of-bounds access at index " + std::to_string(i));
            return T{};
        }
        return ptr_[i];
    }

    void SetValue(uint64_t i, T v) const {
        if (!ptr_ || (len_ > 0 && i >= len_)) {
            AscendSim::internal::SimEngine::Instance().AddWarning(
                "GlobalTensor::SetValue out-of-bounds access at index " + std::to_string(i));
            return;
        }
        ptr_[i] = v;
    }

    uint64_t GetSize() const noexcept { return len_; }
    T* GetPtr() const noexcept { return ptr_; }

private:
    T* ptr_ = nullptr;
    uint64_t len_ = 0;
};

// ---- LocalTensor<T> ----

template <typename T>
class LocalTensor {
public:
    LocalTensor() = default;

    LocalTensor(uint8_t* ptr, uint64_t byteOffset, uint64_t elemCount,
                uint32_t bufId, AscendSim::internal::Pool pool, bool fromQueue) noexcept
        : ptr_(ptr), byteOffset_(byteOffset), elemCount_(elemCount),
          bufId_(bufId), pool_(pool), fromQueue_(fromQueue) {}

    LocalTensor<T> operator[](uint64_t off) const noexcept {
        uint64_t deltaBytes = off * sizeof(T);
        uint64_t remElems = (off < elemCount_) ? (elemCount_ - off) : 0u;
        return LocalTensor<T>(ptr_ ? (ptr_ + deltaBytes) : nullptr,
                              byteOffset_ + deltaBytes, remElems,
                              bufId_, pool_, fromQueue_);
    }

    T GetValue(uint64_t i) const {
        AscendSim::internal::SimEngine::Instance().OnScalarRead(bufId_);
        if (!ptr_ || i >= elemCount_) {
            AscendSim::internal::SimEngine::Instance().AddWarning(
                "LocalTensor::GetValue out-of-bounds access at index " + std::to_string(i));
            return T{};
        }
        T val{};
        std::memcpy(&val, ptr_ + i * sizeof(T), sizeof(T));
        return val;
    }

    void SetValue(uint64_t i, T v) const {
        if (!ptr_ || i >= elemCount_) {
            AscendSim::internal::SimEngine::Instance().AddWarning(
                "LocalTensor::SetValue out-of-bounds access at index " + std::to_string(i));
            return;
        }
        std::memcpy(ptr_ + i * sizeof(T), &v, sizeof(T));
    }

    uint64_t GetSize() const noexcept { return elemCount_; }
    T* GetPtr() const noexcept { return reinterpret_cast<T*>(ptr_); }
    uint8_t* GetRawPtr() const noexcept { return ptr_; }
    uint32_t GetBufId() const noexcept { return bufId_; }
    uint64_t GetByteOffset() const noexcept { return byteOffset_; }
    AscendSim::internal::Pool GetPool() const noexcept { return pool_; }
    bool IsFromQueue() const noexcept { return fromQueue_; }

    template <typename U>
    LocalTensor<U> ReinterpretCast() const noexcept {
        uint64_t totalBytes = elemCount_ * sizeof(T);
        return LocalTensor<U>(ptr_, byteOffset_, totalBytes / sizeof(U),
                              bufId_, pool_, fromQueue_);
    }

private:
    uint8_t* ptr_ = nullptr;
    uint64_t byteOffset_ = 0;
    uint64_t elemCount_ = 0;
    uint32_t bufId_ = 0;
    AscendSim::internal::Pool pool_ = AscendSim::internal::Pool::UB;
    bool fromQueue_ = false;
};

// ---- TQue & TBuf & TPipe ----

class TPipe;

template <QuePosition Pos, int Depth = 1>
class TQue {
public:
    explicit TQue(const char* name = "") : name_(name ? name : "") {}

    template <typename T>
    LocalTensor<T> AllocTensor() {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        auto& core = eng.CurrentCore();
        if (freeSlots_.empty()) {
            eng.AddWarning("TQue::AllocTensor on '" + name_ + "' failed: no free buffer slots (forgot FreeTensor?)");
            return LocalTensor<T>();
        }
        uint32_t id = freeSlots_.front();
        freeSlots_.pop_front();
        eng.OnQueueAlloc(Pos, id);
        auto* slot = core.GetSlot(id);
        return LocalTensor<T>(slot->storage.data(), 0, slotBytes_ / sizeof(T),
                              id, AscendSim::internal::PosToPool(Pos), true);
    }

    template <typename T>
    bool EnQue(const LocalTensor<T>& t) {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        queuedSlots_.push_back(t.GetBufId());
        eng.OnQueueEnQue(Pos, t.GetBufId());
        return true;
    }

    template <typename T>
    LocalTensor<T> DeQue() {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        auto& core = eng.CurrentCore();
        if (queuedSlots_.empty()) {
            eng.AddWarning("TQue::DeQue on '" + name_ + "' failed: queue is empty");
            return LocalTensor<T>();
        }
        uint32_t id = queuedSlots_.front();
        queuedSlots_.pop_front();
        eng.OnQueueDeQue(Pos, id);
        auto* slot = core.GetSlot(id);
        return LocalTensor<T>(slot->storage.data(), 0, slotBytes_ / sizeof(T),
                              id, AscendSim::internal::PosToPool(Pos), true);
    }

    template <typename T>
    void FreeTensor(const LocalTensor<T>& t) {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        uint32_t id = t.GetBufId();
        if (id == 0) return;
        eng.OnQueueFree(Pos, id);
        freeSlots_.push_back(id);
    }

private:
    friend class TPipe;
    std::string name_;
    uint32_t slotBytes_ = 0;
    std::deque<uint32_t> freeSlots_;
    std::deque<uint32_t> queuedSlots_;
};

template <TPosition Pos>
class TBuf {
public:
    explicit TBuf(const char* name = "") : name_(name ? name : "") {}

    template <typename T>
    LocalTensor<T> Get() const {
        auto& core = AscendSim::internal::SimEngine::Instance().CurrentCore();
        auto* slot = core.GetSlot(bufId_);
        if (!slot) return LocalTensor<T>();
        return LocalTensor<T>(slot->storage.data(), 0, bytes_ / sizeof(T),
                              bufId_, AscendSim::internal::PosToPool(Pos), false);
    }

    template <typename T>
    LocalTensor<T> Get(uint32_t elemCount) const {
        auto& core = AscendSim::internal::SimEngine::Instance().CurrentCore();
        auto* slot = core.GetSlot(bufId_);
        if (!slot) return LocalTensor<T>();
        uint64_t capElems = bytes_ / sizeof(T);
        return LocalTensor<T>(slot->storage.data(), 0, std::min<uint64_t>(elemCount, capElems),
                              bufId_, AscendSim::internal::PosToPool(Pos), false);
    }

private:
    friend class TPipe;
    std::string name_;
    uint32_t bufId_ = 0;
    uint32_t bytes_ = 0;
};

class TPipe {
public:
    TPipe() = default;
    ~TPipe() {
        AscendSim::internal::SimEngine::Instance().ReleasePipeAllocations(owned_);
    }

    TPipe(const TPipe&) = delete;
    TPipe& operator=(const TPipe&) = delete;

    template <QuePosition Pos, int Depth>
    void InitBuffer(TQue<Pos, Depth>& q, uint32_t num, uint32_t len, const char* name = "") {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        if (num > static_cast<uint32_t>(Depth)) {
            eng.AddWarning("InitBuffer: num (" + std::to_string(num) +
                           ") exceeds TQue Depth (" + std::to_string(Depth) + ")");
        }
        std::string bname = (name && name[0] != '\0') ? std::string(name) : q.name_;
        if (!bname.empty()) q.name_ = bname;

        std::vector<uint32_t> ids;
        uint32_t aligned = eng.AllocBufferSlots(AscendSim::internal::PosToPool(Pos), num, len, bname, ids, owned_);
        q.slotBytes_ = aligned;
        q.freeSlots_.clear();
        q.queuedSlots_.clear();
        for (uint32_t id : ids) q.freeSlots_.push_back(id);
    }

    template <TPosition Pos>
    void InitBuffer(TBuf<Pos>& b, uint32_t len, const char* name = "") {
        auto& eng = AscendSim::internal::SimEngine::Instance();
        std::string bname = (name && name[0] != '\0') ? std::string(name) : b.name_;
        if (!bname.empty()) b.name_ = bname;

        std::vector<uint32_t> ids;
        uint32_t aligned = eng.AllocBufferSlots(AscendSim::internal::PosToPool(Pos), 1u, len, bname, ids, owned_);
        b.bufId_ = ids.empty() ? 0u : ids[0];
        b.bytes_ = aligned;
    }

private:
    std::vector<std::pair<AscendSim::internal::Pool, uint32_t>> owned_;
};

// ---- Data Movement Instructions (DataCopy / DataCopyPad) ----

template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    auto& core = eng.CurrentCore();
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);

    if (bytes % 32u != 0u) {
        std::ostringstream oss;
        oss << "DataCopy (GM -> " << AscendSim::internal::PoolName(dst.GetPool())
            << ") 32B alignment violation: " << count << " x " << sizeof(T)
            << " B = " << bytes << " B (use DataCopyPad for non-32B-aligned transfers)";
        eng.MarkAlignError(oss.str());
    }

    uint64_t safeCount = std::min<uint64_t>(count, dst.GetSize());
    if (src.GetSize() > 0) safeCount = std::min<uint64_t>(safeCount, src.GetSize());
    if (safeCount > 0 && dst.GetRawPtr() && src.GetPtr()) {
        std::memcpy(dst.GetRawPtr(), src.GetPtr(), static_cast<size_t>(safeCount * sizeof(T)));
    }

    std::string dstName = AscendSim::internal::PoolName(dst.GetPool());
    if (auto* s = core.GetSlot(dst.GetBufId())) dstName = s->name;
    eng.OnMte2Write(dst.GetBufId(), bytes, "DataCopy", "GM -> " + dstName);
}

template <typename T>
inline void DataCopy(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    auto& core = eng.CurrentCore();
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);

    if (bytes % 32u != 0u) {
        std::ostringstream oss;
        oss << "DataCopy (" << AscendSim::internal::PoolName(src.GetPool())
            << " -> GM) 32B alignment violation: " << count << " x " << sizeof(T)
            << " B = " << bytes << " B (use DataCopyPad for non-32B-aligned transfers)";
        eng.MarkAlignError(oss.str());
    }

    std::string srcName = AscendSim::internal::PoolName(src.GetPool());
    if (auto* s = core.GetSlot(src.GetBufId())) srcName = s->name;
    eng.OnMte3Read(src.GetBufId(), src.IsFromQueue(), bytes, "DataCopy", srcName + " -> GM");

    uint64_t safeCount = std::min<uint64_t>(count, src.GetSize());
    if (dst.GetSize() > 0) safeCount = std::min<uint64_t>(safeCount, dst.GetSize());
    if (safeCount > 0 && dst.GetPtr() && src.GetRawPtr()) {
        std::memcpy(dst.GetPtr(), src.GetRawPtr(), static_cast<size_t>(safeCount * sizeof(T)));
    }
}

template <typename T>
inline void DataCopy(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);

    if (bytes % 32u != 0u) {
        std::ostringstream oss;
        oss << "DataCopy (" << AscendSim::internal::PoolName(src.GetPool())
            << " -> " << AscendSim::internal::PoolName(dst.GetPool())
            << ") 32B alignment violation: " << bytes << " B";
        eng.MarkAlignError(oss.str());
    }

    uint64_t safeCount = std::min<uint64_t>({static_cast<uint64_t>(count), dst.GetSize(), src.GetSize()});
    if (safeCount > 0 && dst.GetRawPtr() && src.GetRawPtr()) {
        std::memmove(dst.GetRawPtr(), src.GetRawPtr(), static_cast<size_t>(safeCount * sizeof(T)));
    }

    std::string detail = std::string(AscendSim::internal::PoolName(src.GetPool())) +
                         " -> " + AscendSim::internal::PoolName(dst.GetPool());
    if (src.GetPool() == AscendSim::internal::Pool::L1 &&
        (dst.GetPool() == AscendSim::internal::Pool::L0A || dst.GetPool() == AscendSim::internal::Pool::L0B)) {
        eng.OnMte1Write(dst.GetBufId(), src.GetBufId(), src.IsFromQueue(), bytes, "DataCopy", detail);
    } else {
        eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "DataCopy");
        eng.OnVectorOp(dst.GetBufId(), bytes, "DataCopy");
    }
}

template <typename T>
inline void DataCopyPad(const LocalTensor<T>& dst, const GlobalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    auto& core = eng.CurrentCore();
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);

    uint64_t safeCount = std::min<uint64_t>(count, dst.GetSize());
    if (src.GetSize() > 0) safeCount = std::min<uint64_t>(safeCount, src.GetSize());
    if (safeCount > 0 && dst.GetRawPtr() && src.GetPtr()) {
        std::memcpy(dst.GetRawPtr(), src.GetPtr(), static_cast<size_t>(safeCount * sizeof(T)));
    }
    // Zero-pad tail to 32B boundary inside local buffer if space permits (authentic 910B behavior)
    uint64_t usedBytes = safeCount * sizeof(T);
    uint64_t alignedBytes = ((usedBytes + 31u) / 32u) * 32u;
    uint64_t capBytes = dst.GetSize() * sizeof(T);
    if (dst.GetRawPtr() && alignedBytes > usedBytes && alignedBytes <= capBytes) {
        std::memset(dst.GetRawPtr() + usedBytes, 0, static_cast<size_t>(alignedBytes - usedBytes));
    }

    std::string dstName = AscendSim::internal::PoolName(dst.GetPool());
    if (auto* s = core.GetSlot(dst.GetBufId())) dstName = s->name;
    eng.OnMte2Write(dst.GetBufId(), bytes, "DataCopyPad", "GM -> " + dstName);
}

template <typename T>
inline void DataCopyPad(const GlobalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    auto& core = eng.CurrentCore();
    uint64_t bytes = static_cast<uint64_t>(count) * sizeof(T);

    std::string srcName = AscendSim::internal::PoolName(src.GetPool());
    if (auto* s = core.GetSlot(src.GetBufId())) srcName = s->name;
    eng.OnMte3Read(src.GetBufId(), src.IsFromQueue(), bytes, "DataCopyPad", srcName + " -> GM");

    uint64_t safeCount = std::min<uint64_t>(count, src.GetSize());
    if (dst.GetSize() > 0) safeCount = std::min<uint64_t>(safeCount, dst.GetSize());
    if (safeCount > 0 && dst.GetPtr() && src.GetRawPtr()) {
        std::memcpy(dst.GetPtr(), src.GetRawPtr(), static_cast<size_t>(safeCount * sizeof(T)));
    }
}

// ---- Vector Compute Instructions ----

namespace detail {

template <typename T>
inline T read_elem(const LocalTensor<T>& t, uint32_t i) noexcept {
    T v{};
    std::memcpy(&v, t.GetRawPtr() + static_cast<size_t>(i) * sizeof(T), sizeof(T));
    return v;
}

template <typename T>
inline void write_elem(const LocalTensor<T>& t, uint32_t i, T v) noexcept {
    std::memcpy(t.GetRawPtr() + static_cast<size_t>(i) * sizeof(T), &v, sizeof(T));
}

template <typename T>
inline float to_f32(T v) noexcept {
    return static_cast<float>(v);
}

template <typename DstT, typename SrcT>
inline DstT cast_scalar(SrcT v, RoundMode mode) noexcept {
    if constexpr (std::is_same_v<DstT, SrcT>) {
        return v;
    } else if constexpr (std::is_same_v<DstT, half>) {
        return half(static_cast<float>(v));
    } else if constexpr (std::is_same_v<DstT, bfloat16_t>) {
        return bfloat16_t(static_cast<float>(v));
    } else if constexpr (std::is_same_v<DstT, float>) {
        return static_cast<float>(v);
    } else if constexpr (std::is_integral_v<DstT>) {
        double dv = static_cast<double>(static_cast<float>(v));
        if constexpr (std::is_integral_v<SrcT>) {
            dv = static_cast<double>(v);
        } else {
            switch (mode) {
                case RoundMode::CAST_RINT:  dv = round_half_to_even(dv); break;
                case RoundMode::CAST_FLOOR: dv = std::floor(dv); break;
                case RoundMode::CAST_CEIL:  dv = std::ceil(dv); break;
                case RoundMode::CAST_TRUNC:
                case RoundMode::CAST_NONE:
                default:                    dv = std::trunc(dv); break;
            }
        }
        double lo = static_cast<double>(std::numeric_limits<DstT>::min());
        double hi = static_cast<double>(std::numeric_limits<DstT>::max());
        if (std::isnan(dv)) return DstT{0};
        if (dv < lo) dv = lo;
        if (dv > hi) dv = hi;
        return static_cast<DstT>(dv);
    } else {
        return static_cast<DstT>(static_cast<float>(v));
    }
}

} // namespace detail

template <typename T>
inline void Add(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src0.GetBufId(), src0.IsFromQueue(), "Add");
    eng.CheckVectorInput(src1.GetBufId(), src1.IsFromQueue(), "Add");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src0.GetSize(), src1.GetSize()}));
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, static_cast<T>(detail::read_elem(src0, i) + detail::read_elem(src1, i)));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Add");
}

template <typename T>
inline void Sub(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src0.GetBufId(), src0.IsFromQueue(), "Sub");
    eng.CheckVectorInput(src1.GetBufId(), src1.IsFromQueue(), "Sub");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src0.GetSize(), src1.GetSize()}));
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, static_cast<T>(detail::read_elem(src0, i) - detail::read_elem(src1, i)));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Sub");
}

template <typename T>
inline void Mul(const LocalTensor<T>& dst, const LocalTensor<T>& src0, const LocalTensor<T>& src1, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src0.GetBufId(), src0.IsFromQueue(), "Mul");
    eng.CheckVectorInput(src1.GetBufId(), src1.IsFromQueue(), "Mul");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src0.GetSize(), src1.GetSize()}));
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, static_cast<T>(detail::read_elem(src0, i) * detail::read_elem(src1, i)));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Mul");
}

template <typename T, typename S>
inline void Muls(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Muls");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    T sc = static_cast<T>(static_cast<float>(scalar));
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, static_cast<T>(detail::read_elem(src, i) * sc));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Muls");
}

template <typename T, typename S>
inline void Adds(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Adds");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    T sc = static_cast<T>(static_cast<float>(scalar));
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, static_cast<T>(detail::read_elem(src, i) + sc));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Adds");
}

template <typename T, typename S>
inline void Maxs(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Maxs");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    T sc = static_cast<T>(static_cast<float>(scalar));
    for (uint32_t i = 0; i < n; ++i) {
        T v = detail::read_elem(src, i);
        detail::write_elem(dst, i, (v > sc) ? v : sc);
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Maxs");
}

template <typename T, typename S>
inline void Mins(const LocalTensor<T>& dst, const LocalTensor<T>& src, S scalar, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Mins");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    T sc = static_cast<T>(static_cast<float>(scalar));
    for (uint32_t i = 0; i < n; ++i) {
        T v = detail::read_elem(src, i);
        detail::write_elem(dst, i, (v < sc) ? v : sc);
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Mins");
}

template <typename T>
inline void Abs(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Abs");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    for (uint32_t i = 0; i < n; ++i) {
        float v = std::fabs(detail::to_f32(detail::read_elem(src, i)));
        detail::write_elem(dst, i, static_cast<T>(v));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Abs");
}

template <typename T>
inline void Relu(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Relu");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    T zero = static_cast<T>(0.0f);
    for (uint32_t i = 0; i < n; ++i) {
        T v = detail::read_elem(src, i);
        detail::write_elem(dst, i, (detail::to_f32(v) > 0.0f) ? v : zero);
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Relu");
}

template <typename T, typename S>
inline void Duplicate(const LocalTensor<T>& dst, S scalar, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(count, dst.GetSize()));
    T sc = static_cast<T>(static_cast<float>(scalar));
    if constexpr (std::is_integral_v<T> && std::is_integral_v<S>) {
        sc = static_cast<T>(scalar);
    }
    for (uint32_t i = 0; i < n; ++i) {
        detail::write_elem(dst, i, sc);
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "Duplicate");
}

template <typename DstT, typename SrcT>
inline void Cast(const LocalTensor<DstT>& dst, const LocalTensor<SrcT>& src, RoundMode mode, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Cast");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>({count, dst.GetSize(), src.GetSize()}));
    for (uint32_t i = 0; i < n; ++i) {
        SrcT sv = detail::read_elem(src, i);
        detail::write_elem(dst, i, detail::cast_scalar<DstT, SrcT>(sv, mode));
    }
    uint64_t bytes = static_cast<uint64_t>(count) * std::max(sizeof(DstT), sizeof(SrcT));
    eng.OnVectorOp(dst.GetBufId(), bytes, "Cast");
}

template <typename T>
inline void ReduceMax(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "ReduceMax");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(count, src.GetSize()));
    if (n > 0 && dst.GetSize() > 0) {
        T best = detail::read_elem(src, 0);
        for (uint32_t i = 1; i < n; ++i) {
            T v = detail::read_elem(src, i);
            if (detail::to_f32(v) > detail::to_f32(best)) best = v;
        }
        detail::write_elem(dst, 0, best);
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "ReduceMax", 8u);
}

template <typename T>
inline void ReduceMax(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                      const LocalTensor<T>& /*workLocal*/, uint32_t count, bool /*calIndex*/ = false) {
    ReduceMax(dst, src, count);
}

template <typename T>
inline T ReduceMaxScalar(const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "ReduceMaxScalar");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(count, src.GetSize()));
    T best = (n > 0) ? detail::read_elem(src, 0) : T{};
    for (uint32_t i = 1; i < n; ++i) {
        T v = detail::read_elem(src, i);
        if (detail::to_f32(v) > detail::to_f32(best)) best = v;
    }
    eng.OnVectorOp(0u, static_cast<uint64_t>(count) * sizeof(T), "ReduceMax", 8u);
    return best;
}

template <typename T>
inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "ReduceSum");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(count, src.GetSize()));
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += static_cast<double>(detail::to_f32(detail::read_elem(src, i)));
    }
    if (dst.GetSize() > 0) {
        detail::write_elem(dst, 0, static_cast<T>(static_cast<float>(acc)));
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(count) * sizeof(T), "ReduceSum", 8u);
}

template <typename T>
inline void ReduceSum(const LocalTensor<T>& dst, const LocalTensor<T>& src,
                      const LocalTensor<T>& /*workLocal*/, uint32_t count) {
    ReduceSum(dst, src, count);
}

template <typename T>
inline float ReduceSumScalar(const LocalTensor<T>& src, uint32_t count) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "ReduceSumScalar");
    uint32_t n = static_cast<uint32_t>(std::min<uint64_t>(count, src.GetSize()));
    double acc = 0.0;
    for (uint32_t i = 0; i < n; ++i) {
        acc += static_cast<double>(detail::to_f32(detail::read_elem(src, i)));
    }
    eng.OnVectorOp(0u, static_cast<uint64_t>(count) * sizeof(T), "ReduceSum", 8u);
    return static_cast<float>(acc);
}

// Brcb: broadcasts each src[0 .. repeat*8 - 1] into 8 contiguous elements in dst
template <typename T>
inline void Brcb(const LocalTensor<T>& dst, const LocalTensor<T>& src, uint32_t repeat) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    eng.CheckVectorInput(src.GetBufId(), src.IsFromQueue(), "Brcb");
    uint32_t srcCount = repeat * 8u;
    for (uint32_t i = 0; i < srcCount && i < src.GetSize(); ++i) {
        T val = detail::read_elem(src, i);
        for (uint32_t k = 0; k < 8u; ++k) {
            uint32_t outIdx = i * 8u + k;
            if (outIdx < dst.GetSize()) {
                detail::write_elem(dst, outIdx, val);
            }
        }
    }
    eng.OnVectorOp(dst.GetBufId(), static_cast<uint64_t>(repeat) * 64u * sizeof(T), "Brcb");
}

// ---- Matrix Compute Instructions (Mmad / Fixpipe) ----

inline void Mmad(const LocalTensor<int32_t>& c0,
                 const LocalTensor<int8_t>& a0,
                 const LocalTensor<int8_t>& b0,
                 uint32_t m, uint32_t n, uint32_t k,
                 bool initZero = true) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    if (a0.GetPool() != AscendSim::internal::Pool::L0A) {
        eng.AddWarning("Mmad: matrix A should reside in L0A (TPosition::A2)");
    }
    if (b0.GetPool() != AscendSim::internal::Pool::L0B) {
        eng.AddWarning("Mmad: matrix B should reside in L0B (TPosition::B2)");
    }
    if (c0.GetPool() != AscendSim::internal::Pool::L0C) {
        eng.AddWarning("Mmad: accumulator C should reside in L0C (TPosition::CO1)");
    }

    const int8_t* pa = a0.GetPtr();
    const int8_t* pb = b0.GetPtr();
    int32_t* pc = c0.GetPtr();
    if (pa && pb && pc) {
        uint64_t maxA = a0.GetSize();
        uint64_t maxB = b0.GetSize();
        uint64_t maxC = c0.GetSize();
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                uint64_t cIdx = static_cast<uint64_t>(i) * n + j;
                if (cIdx >= maxC) continue;
                int32_t acc = initZero ? 0 : pc[cIdx];
                for (uint32_t p = 0; p < k; ++p) {
                    uint64_t aIdx = static_cast<uint64_t>(i) * k + p;
                    uint64_t bIdx = static_cast<uint64_t>(p) * n + j;
                    if (aIdx < maxA && bIdx < maxB) {
                        acc += static_cast<int32_t>(pa[aIdx]) * static_cast<int32_t>(pb[bIdx]);
                    }
                }
                pc[cIdx] = acc;
            }
        }
    }

    uint64_t bytes = static_cast<uint64_t>(m) * k + static_cast<uint64_t>(k) * n + static_cast<uint64_t>(m) * n * 4u;
    eng.OnCubeMmad(c0.GetBufId(), a0.GetBufId(), a0.IsFromQueue(), b0.GetBufId(), b0.IsFromQueue(), m, n, k, bytes);
}

inline void Mmad(const LocalTensor<float>& c0,
                 const LocalTensor<half>& a0,
                 const LocalTensor<half>& b0,
                 uint32_t m, uint32_t n, uint32_t k,
                 bool initZero = true) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    if (a0.GetPool() != AscendSim::internal::Pool::L0A) {
        eng.AddWarning("Mmad: matrix A should reside in L0A (TPosition::A2)");
    }
    if (b0.GetPool() != AscendSim::internal::Pool::L0B) {
        eng.AddWarning("Mmad: matrix B should reside in L0B (TPosition::B2)");
    }
    if (c0.GetPool() != AscendSim::internal::Pool::L0C) {
        eng.AddWarning("Mmad: accumulator C should reside in L0C (TPosition::CO1)");
    }

    const half* pa = a0.GetPtr();
    const half* pb = b0.GetPtr();
    float* pc = c0.GetPtr();
    if (pa && pb && pc) {
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                float acc = initZero ? 0.0f : pc[i * n + j];
                for (uint32_t p = 0; p < k; ++p) {
                    acc += static_cast<float>(pa[i * k + p]) * static_cast<float>(pb[p * n + j]);
                }
                pc[i * n + j] = acc;
            }
        }
    }

    uint64_t bytes = static_cast<uint64_t>(m) * k * 2u + static_cast<uint64_t>(k) * n * 2u + static_cast<uint64_t>(m) * n * 4u;
    eng.OnCubeMmad(c0.GetBufId(), a0.GetBufId(), a0.IsFromQueue(), b0.GetBufId(), b0.IsFromQueue(), m, n, k, bytes);
}

template <typename OutT>
inline void Fixpipe(const GlobalTensor<OutT>& dst,
                    const LocalTensor<int32_t>& c0,
                    uint32_t m, uint32_t n, uint32_t dstStride,
                    QuantMode_t qmode = QuantMode_t::NoQuant,
                    uint64_t deqScalar = 0) {
    auto& eng = AscendSim::internal::SimEngine::Instance();
    if (c0.GetPool() != AscendSim::internal::Pool::L0C) {
        eng.AddWarning("Fixpipe: source tensor should reside in L0C (TPosition::CO1)");
    }

    float deqScaleF32 = 1.0f;
    if (qmode == QuantMode_t::DEQF16) {
        uint32_t rawBits = static_cast<uint32_t>(deqScalar & 0xFFFFFFFFull);
        deqScaleF32 = detail::bits_to_float(rawBits);
    }

    const int32_t* pc = c0.GetPtr();
    OutT* pd = dst.GetPtr();
    if (pc && pd) {
        uint64_t maxC = c0.GetSize();
        uint64_t maxD = dst.GetSize();
        for (uint32_t i = 0; i < m; ++i) {
            for (uint32_t j = 0; j < n; ++j) {
                uint64_t srcIdx = static_cast<uint64_t>(i) * n + j;
                uint64_t dstIdx = static_cast<uint64_t>(i) * dstStride + j;
                if (srcIdx >= maxC) continue;
                if (maxD > 0 && dstIdx >= maxD) continue;
                if (qmode == QuantMode_t::DEQF16) {
                    float fval = static_cast<float>(pc[srcIdx]) * deqScaleF32;
                    half hval(fval);
                    if constexpr (std::is_same_v<OutT, half>) {
                        pd[dstIdx] = hval;
                    } else {
                        pd[dstIdx] = static_cast<OutT>(static_cast<float>(hval));
                    }
                } else {
                    if constexpr (std::is_same_v<OutT, half>) {
                        pd[dstIdx] = half(static_cast<float>(pc[srcIdx]));
                    } else if constexpr (std::is_same_v<OutT, bfloat16_t>) {
                        pd[dstIdx] = bfloat16_t(static_cast<float>(pc[srcIdx]));
                    } else {
                        pd[dstIdx] = static_cast<OutT>(pc[srcIdx]);
                    }
                }
            }
        }
    }

    uint64_t outBytes = static_cast<uint64_t>(m) * n * sizeof(OutT);
    eng.OnFixpipe(c0.GetBufId(), m, n, outBytes, qmode);
}

// ---- Synchronization & Multi-Core Intrinsics ----

template <HardEvent Ev>
inline void SetFlag(int id) {
    AscendSim::internal::SimEngine::Instance().SetFlag(Ev, id);
}

template <HardEvent Ev>
inline void WaitFlag(int id) {
    AscendSim::internal::SimEngine::Instance().WaitFlag(Ev, id);
}

template <int Pipe>
inline void PipeBarrier() {
    AscendSim::internal::SimEngine::Instance().PipeBarrier(Pipe);
}

template <int Mode, int Pipe>
inline void CrossCoreSetFlag(int flagId) {
    AscendSim::internal::SimEngine::Instance().CrossCoreSetFlag(Mode, Pipe, flagId);
}

template <int Mode = 2>
inline void CrossCoreWaitFlag(int flagId) {
    AscendSim::internal::SimEngine::Instance().CrossCoreWaitFlag(Mode, flagId);
}

inline uint32_t GetBlockIdx() noexcept {
    return AscendSim::internal::SimEngine::Instance().CurrentCore().blockIdx;
}

inline uint32_t GetBlockNum() noexcept {
    return AscendSim::internal::SimEngine::Instance().CurrentCore().blockNum;
}

inline uint32_t GetSubBlockIdx() noexcept {
    return AscendSim::internal::SimEngine::Instance().CurrentCore().subBlockIdx;
}

inline uint32_t GetSubBlockNum() noexcept {
    return AscendSim::internal::SimEngine::Instance().CurrentCore().subBlockNum;
}

} // namespace AscendC
