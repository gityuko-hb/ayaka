/*
 * Multi-precision HostExperts worker pool, scalar reference row kernels, runtime SIMD dispatch,
 * and C entry points (legacy FP8 block-128 + format-polymorphic V2).
 */

#include "host_experts.h"

#include <math.h>
#include <string.h>

#include <algorithm>
#include <array>
#include <new>

#include "ayaka_kernels.h"

#if defined(_M_X64)
#include <intrin.h>
#elif defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace ayaka {

namespace {

constexpr int32_t kInnerUnit = 16;
constexpr int32_t kDownUnit = 64;
constexpr int32_t kSpins = 4096;

constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

inline void cpu_relax() {
#if defined(_M_X64) || defined(__x86_64__)
    _mm_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield");
#endif
}

inline float e4m3(uint8_t v) {
    const int32_t exponent = (v >> 3) & 15;
    const int32_t mantissa = v & 7;
    if (exponent == 15 && mantissa == 7) {
        return 0.0f;
    }
    const float value = exponent == 0
                            ? ldexpf(static_cast<float>(mantissa), -9)
                            : ldexpf(static_cast<float>(8 + mantissa), exponent - 10);
    return (v & 0x80) != 0 ? -value : value;
}

const float* e4m3_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> values{};
        for (int32_t v = 0; v < 256; ++v) {
            values[static_cast<size_t>(v)] = e4m3(static_cast<uint8_t>(v));
        }
        return values;
    }();
    return table.data();
}

inline uint16_t to_bf16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>((bits + 0x7FFFu + ((bits >> 16) & 1u)) >> 16);
}

inline float from_bf16(uint16_t value) {
    const uint32_t bits = static_cast<uint32_t>(value) << 16;
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

inline float from_fp16(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t man = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            uint32_t m = man;
            int32_t e = -14;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

inline uint16_t to_fp16(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127;
    const uint32_t man = bits & 0x007FFFFFu;
    if (exp == 128) {
        return static_cast<uint16_t>(sign | 0x7C00u | (man != 0 ? (0x0200u | (man >> 13)) : 0u));
    }
    if (exp > 15) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp < -24) {
        return static_cast<uint16_t>(sign);
    }
    if (exp < -14) {
        const uint32_t shift = static_cast<uint32_t>(-14 - exp);
        const uint32_t full = 0x00800000u | man;
        const uint32_t half_lsb = 1u << (12u + shift);
        const uint32_t round_mask = (1u << (13u + shift)) - 1u;
        uint32_t rounded = full >> (13u + shift);
        const uint32_t rem = full & round_mask;
        if (rem > half_lsb || (rem == half_lsb && (rounded & 1u))) {
            rounded += 1u;
        }
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t h_exp = static_cast<uint32_t>(exp + 15);
    uint32_t h_man = man >> 13;
    const uint32_t rem = man & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h_man & 1u))) {
        h_man += 1u;
        if (h_man == 0x0400u) {
            h_man = 0;
            if (h_exp + 1u >= 31u) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
            return static_cast<uint16_t>(sign | ((h_exp + 1u) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (h_exp << 10) | h_man);
}

bool has_avx512bw() {
#if defined(_M_X64)
    int info[4]{};
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 30)) != 0;
#elif defined(__x86_64__)
    unsigned int a = 0, b = 0, c = 0, d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & (1u << 30)) != 0;
#else
    return false;
#endif
}

// Adapter for legacy fp8_rows_* signatures.
void fp8_block128_adapter_scalar(
    const HostRowParams& p, int32_t begin, int32_t end,
    const float* const* x, float* const* out, int32_t rows
) {
    fp8_rows_scalar(p.w, reinterpret_cast<const float*>(p.scales), p.columns, begin, end, x, out, rows);
}

#if defined(_M_X64) || defined(__x86_64__)
void fp8_block128_adapter_avx2(
    const HostRowParams& p, int32_t begin, int32_t end,
    const float* const* x, float* const* out, int32_t rows
) {
    fp8_rows_avx2(p.w, reinterpret_cast<const float*>(p.scales), p.columns, begin, end, x, out, rows);
}

void fp8_block128_adapter_avx512(
    const HostRowParams& p, int32_t begin, int32_t end,
    const float* const* x, float* const* out, int32_t rows
) {
    fp8_rows_avx512(p.w, reinterpret_cast<const float*>(p.scales), p.columns, begin, end, x, out, rows);
}
#endif

HostRowsKernel best_rows_kernel(int32_t format) {
#if defined(_M_X64) || defined(__x86_64__)
    const int32_t level = ayaka_cpu_simd_level();
    const bool avx512f = level >= 2;
    const bool avx512bw = avx512f && has_avx512bw();
    const bool avx2 = level >= 1;
#else
    const bool avx512f = false;
    const bool avx512bw = false;
    const bool avx2 = false;
#endif
    switch (format) {
        case AYAKA_WFMT_FP32:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512f) return fp32_rows_avx512;
            if (avx2) return fp32_rows_avx2;
#endif
            return fp32_rows_scalar;
        case AYAKA_WFMT_BF16:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512f) return bf16_rows_avx512;
            if (avx2) return bf16_rows_avx2;
#endif
            return bf16_rows_scalar;
        case AYAKA_WFMT_FP16:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512f) return fp16_rows_avx512;
            if (avx2) return fp16_rows_avx2;
#endif
            return fp16_rows_scalar;
        case AYAKA_WFMT_FP8_BLOCK128:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return fp8_block128_adapter_avx512;
            if (avx2) return fp8_block128_adapter_avx2;
#endif
            return fp8_block128_adapter_scalar;
        case AYAKA_WFMT_FP8_CHANNEL:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return fp8_channel_rows_avx512;
            if (avx2) return fp8_channel_rows_avx2;
#endif
            return fp8_channel_rows_scalar;
        case AYAKA_WFMT_INT4_G128_SYM:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return int4_sym_rows_avx512;
            if (avx2) return int4_sym_rows_avx2;
#endif
            return int4_sym_rows_scalar;
        case AYAKA_WFMT_INT4_G128_ASYM:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return int4_asym_rows_avx512;
            if (avx2) return int4_asym_rows_avx2;
#endif
            return int4_asym_rows_scalar;
        case AYAKA_WFMT_MXFP4_BLK32:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return mxfp4_rows_avx512;
            if (avx2) return mxfp4_rows_avx2;
#endif
            return mxfp4_rows_scalar;
        case AYAKA_WFMT_NVFP4_BLK16:
#if defined(_M_X64) || defined(__x86_64__)
            if (avx512bw) return nvfp4_rows_avx512;
            if (avx2) return nvfp4_rows_avx2;
#endif
            return nvfp4_rows_scalar;
        default:
            return nullptr;
    }
}

bool validate_layout_v2(const AyakaExpertLayoutV2& l) {
    if (l.hidden <= 0 || l.inner <= 0 || l.gate_up_at < 0 || l.down_at < 0) {
        return false;
    }
    if (l.compute_dtype < AYAKA_DTYPE_BF16 || l.compute_dtype > AYAKA_DTYPE_FP32) {
        return false;
    }
    switch (l.format) {
        case AYAKA_WFMT_FP32:
        case AYAKA_WFMT_BF16:
        case AYAKA_WFMT_FP16:
            return true;
        case AYAKA_WFMT_FP8_BLOCK128:
            return (l.hidden % kBlock == 0) && (l.inner % kBlock == 0) &&
                   l.gate_up_scale_at >= 0 && l.down_scale_at >= 0;
        case AYAKA_WFMT_FP8_CHANNEL:
            return l.gate_up_scale_at >= 0 && l.down_scale_at >= 0;
        case AYAKA_WFMT_INT4_G128_SYM:
            return l.group_size > 0 && (l.group_size % 8 == 0) &&
                   (l.hidden % l.group_size == 0) && (l.inner % l.group_size == 0) &&
                   l.gate_up_scale_at >= 0 && l.down_scale_at >= 0;
        case AYAKA_WFMT_INT4_G128_ASYM:
            return l.group_size > 0 && (l.group_size % 8 == 0) &&
                   (l.hidden % l.group_size == 0) && (l.inner % l.group_size == 0) &&
                   l.gate_up_scale_at >= 0 && l.down_scale_at >= 0 &&
                   l.gate_up_zp_at >= 0 && l.down_zp_at >= 0;
        case AYAKA_WFMT_MXFP4_BLK32:
            return (l.hidden % 32 == 0) && (l.inner % 32 == 0) &&
                   l.gate_up_scale_at >= 0 && l.down_scale_at >= 0;
        case AYAKA_WFMT_NVFP4_BLK16:
            return (l.hidden % 16 == 0) && (l.inner % 16 == 0) &&
                   l.gate_up_scale_at >= 0 && l.down_scale_at >= 0;
        default:
            return false;
    }
}

AyakaExpertLayoutV2 from_legacy_layout(const ExpertLayout& l) {
    AyakaExpertLayoutV2 out{};
    out.format = AYAKA_WFMT_FP8_BLOCK128;
    out.compute_dtype = AYAKA_DTYPE_BF16;
    out.hidden = l.hidden;
    out.inner = l.inner;
    out.group_size = kBlock;
    out.zp_offset = 0;
    out.slab_bytes = 0;
    out.gate_up_at = l.gate_up_at;
    out.gate_up_scale_at = l.gate_up_scale_at;
    out.gate_up_zp_at = -1;
    out.down_at = l.down_at;
    out.down_scale_at = l.down_scale_at;
    out.down_zp_at = -1;
    out.gate_up_global_scale = 1.0f;
    out.down_global_scale = 1.0f;
    return out;
}

inline uint64_t pack(uint64_t epoch, int32_t units) {
    return (epoch << 40) | (static_cast<uint64_t>(units) << 20);
}
inline int32_t units_of(uint64_t ticket) { return static_cast<int32_t>((ticket >> 20) & 0xFFFFF); }
inline int32_t next_of(uint64_t ticket) { return static_cast<int32_t>(ticket & 0xFFFFF); }

}  // namespace

float host_load_act_elem(const void* src, int64_t idx, int32_t compute_dtype) {
    if (compute_dtype == AYAKA_DTYPE_BF16) {
        return from_bf16(reinterpret_cast<const uint16_t*>(src)[idx]);
    }
    if (compute_dtype == AYAKA_DTYPE_FP16) {
        return from_fp16(reinterpret_cast<const uint16_t*>(src)[idx]);
    }
    return reinterpret_cast<const float*>(src)[idx];
}

void host_store_act_elem(void* dst, int64_t idx, float value, int32_t compute_dtype) {
    if (compute_dtype == AYAKA_DTYPE_BF16) {
        reinterpret_cast<uint16_t*>(dst)[idx] = to_bf16(value);
    } else if (compute_dtype == AYAKA_DTYPE_FP16) {
        reinterpret_cast<uint16_t*>(dst)[idx] = to_fp16(value);
    } else {
        reinterpret_cast<float*>(dst)[idx] = value;
    }
}

int32_t host_act_elem_bytes(int32_t compute_dtype) {
    return compute_dtype == AYAKA_DTYPE_FP32 ? 4 : 2;
}

float host_round_act_elem(float value, int32_t compute_dtype) {
    if (compute_dtype == AYAKA_DTYPE_BF16) {
        return from_bf16(to_bf16(value));
    }
    if (compute_dtype == AYAKA_DTYPE_FP16) {
        return from_fp16(to_fp16(value));
    }
    return value;
}

// =========================================================================
// Scalar reference row kernels for all 9 formats
// =========================================================================

void fp8_rows_scalar(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const float* table = e4m3_table();
    const int32_t blocks = columns / kBlock;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = w + static_cast<int64_t>(n) * columns;
        const float* scale = scales + static_cast<int64_t>(n / kBlock) * blocks;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t b = 0; b < blocks; ++b) {
                float part = 0.0f;
                for (int32_t k = b * kBlock; k < (b + 1) * kBlock; ++k) {
                    part += table[row[k]] * x[m][k];
                }
                total += part * scale[b];
            }
            out[m][n] = total;
        }
    }
}

void fp8_channel_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const float* table = e4m3_table();
    const auto* scales = reinterpret_cast<const float*>(params.scales);
    const int32_t cols = params.columns;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * cols;
        const float sc = scales[n];
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t k = 0; k < cols; ++k) {
                total += table[row[k]] * x[m][k];
            }
            out[m][n] = total * sc;
        }
    }
}

void fp32_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const float*>(params.w);
    const int32_t cols = params.columns;
    for (int32_t n = begin; n < end; ++n) {
        const float* row = w + static_cast<int64_t>(n) * cols;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t k = 0; k < cols; ++k) {
                total += row[k] * x[m][k];
            }
            out[m][n] = total;
        }
    }
}

void bf16_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    const int32_t cols = params.columns;
    for (int32_t n = begin; n < end; ++n) {
        const uint16_t* row = w + static_cast<int64_t>(n) * cols;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t k = 0; k < cols; ++k) {
                total += from_bf16(row[k]) * x[m][k];
            }
            out[m][n] = total;
        }
    }
}

void fp16_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    const int32_t cols = params.columns;
    for (int32_t n = begin; n < end; ++n) {
        const uint16_t* row = w + static_cast<int64_t>(n) * cols;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t k = 0; k < cols; ++k) {
                total += from_fp16(row[k]) * x[m][k];
            }
            out[m][n] = total;
        }
    }
}

namespace {

template <bool Symmetric>
void int4_rows_scalar_impl(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const int32_t cols = params.columns;
    const int32_t group_size = params.group_size;
    const int32_t num_groups = cols / group_size;
    const int32_t row_bytes = cols / 2;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const int64_t s_base = static_cast<int64_t>(n) * num_groups;
        const uint8_t* z_row = Symmetric ? nullptr : (params.zeros + s_base);
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t g = 0; g < num_groups; ++g) {
                const float sc = host_load_act_elem(params.scales, s_base + g, params.compute_dtype);
                const float zp = Symmetric ? 8.0f
                                           : static_cast<float>(
                                                 static_cast<int32_t>(z_row[g]) + params.zp_offset
                                             );
                const int32_t k0 = g * group_size;
                float part = 0.0f;
                for (int32_t k = 0; k < group_size; k += 2) {
                    const uint8_t byte = row[(k0 + k) >> 1];
                    const float q0 = static_cast<float>(byte & 0x0Fu) - zp;
                    const float q1 = static_cast<float>(byte >> 4) - zp;
                    part += q0 * x[m][k0 + k] + q1 * x[m][k0 + k + 1];
                }
                total += part * sc;
            }
            out[m][n] = total;
        }
    }
}

}  // namespace

void int4_sym_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    int4_rows_scalar_impl<true>(params, begin, end, x, out, rows);
}

void int4_asym_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    int4_rows_scalar_impl<false>(params, begin, end, x, out, rows);
}

void mxfp4_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const int32_t cols = params.columns;
    const int32_t blocks = cols / 32;
    const int32_t row_bytes = cols / 2;
    const auto* scales = reinterpret_cast<const uint8_t*>(params.scales);
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * blocks;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t b = 0; b < blocks; ++b) {
                const int32_t k0 = b * 32;
                const uint8_t* bp = row + static_cast<int64_t>(b) * 16;
                const int32_t exp = static_cast<int32_t>(sc_row[b]) - 127;
                float part = 0.0f;
                for (int32_t i = 0; i < 16; ++i) {
                    const uint8_t byte = bp[i];
                    part += kE2M1Lut[byte & 0x0Fu] * x[m][k0 + 2 * i];
                    part += kE2M1Lut[byte >> 4] * x[m][k0 + 2 * i + 1];
                }
                total += ldexpf(part, exp);
            }
            out[m][n] = total;
        }
    }
}

void nvfp4_rows_scalar(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const int32_t cols = params.columns;
    const int32_t blocks = cols / 16;
    const int32_t row_bytes = cols / 2;
    const auto* scales = reinterpret_cast<const uint8_t*>(params.scales);
    const float* fp8_tbl = e4m3_table();
    const float gscale = params.global_scale;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * blocks;
        for (int32_t m = 0; m < rows; ++m) {
            float total = 0.0f;
            for (int32_t b = 0; b < blocks; ++b) {
                const int32_t k0 = b * 16;
                const uint8_t* bp = row + static_cast<int64_t>(b) * 8;
                const float sc = fp8_tbl[sc_row[b]];
                float part = 0.0f;
                for (int32_t i = 0; i < 8; ++i) {
                    const uint8_t byte = bp[i];
                    part += kE2M1Lut[byte & 0x0Fu] * x[m][k0 + 2 * i];
                    part += kE2M1Lut[byte >> 4] * x[m][k0 + 2 * i + 1];
                }
                total += part * sc;
            }
            out[m][n] = total * gscale;
        }
    }
}

// =========================================================================
// HostExperts thread pool & polymorphic execution
// =========================================================================

HostExperts::HostExperts(const ExpertLayout& layout, int32_t threads)
    : HostExperts(from_legacy_layout(layout), threads) {}

HostExperts::HostExperts(const AyakaExpertLayoutV2& layout, int32_t threads)
    : layout_(layout), rows_kernel_(best_rows_kernel(layout.format)) {
    start_workers(threads);
}

void HostExperts::start_workers(int32_t threads) {
    for (int32_t i = 1; i < threads; ++i) {
        workers_.emplace_back([this] { work_loop(); });
    }
}

HostExperts::~HostExperts() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.store(true, std::memory_order_release);
        active_.store(1, std::memory_order_release);
    }
    wake_.notify_all();
    for (std::thread& worker : workers_) {
        worker.join();
    }
}

void HostExperts::enter() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        active_.fetch_add(1, std::memory_order_release);
    }
    wake_.notify_all();
}

void HostExperts::leave() { active_.fetch_sub(1, std::memory_order_release); }

void HostExperts::work_loop() {
    int32_t idle = 0;
    for (;;) {
        if (take_unit()) {
            idle = 0;
            continue;
        }
        if (active_.load(std::memory_order_acquire) == 0) {
            std::unique_lock<std::mutex> lock(mutex_);
            wake_.wait(lock, [this] { return active_.load(std::memory_order_acquire) > 0; });
            idle = 0;
        }
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        cpu_relax();
        if (++idle % kSpins == 0) {
            std::this_thread::yield();
        }
    }
}

bool HostExperts::take_unit() {
    uint64_t ticket = ticket_.load(std::memory_order_acquire);
    if (next_of(ticket) >= units_of(ticket)) {
        return false;
    }
    ticket = ticket_.fetch_add(1, std::memory_order_acq_rel);
    if (next_of(ticket) >= units_of(ticket)) {
        return false;
    }
    do_unit(next_of(ticket));
    done_.fetch_add(1, std::memory_order_release);
    return true;
}

void HostExperts::do_unit(int32_t unit) {
    const int32_t hidden = layout_.hidden;
    const int32_t inner = layout_.inner;
    const int32_t each = phase_ == 0 ? ((inner + kInnerUnit - 1) / kInnerUnit)
                                     : ((hidden + kDownUnit - 1) / kDownUnit);
    const int32_t index = unit / each;
    const ExpertJob& job = jobs_[index];
    float* act[kMaxExpertRows];
    for (int32_t m = 0; m < job.rows; ++m) {
        act[m] = act_.data() + (static_cast<int64_t>(index) * kMaxExpertRows + m) * inner;
    }

    if (phase_ == 0) {
        const int32_t begin = (unit % each) * kInnerUnit;
        const int32_t end = std::min(begin + kInnerUnit, inner);
        const int32_t count = end - begin;
        float gate[kMaxExpertRows][kInnerUnit];
        float up[kMaxExpertRows][kInnerUnit];
        float* gates[kMaxExpertRows];
        float* ups[kMaxExpertRows];
        for (int32_t m = 0; m < job.rows; ++m) {
            gates[m] = gate[m] - begin;
            ups[m] = up[m] - (inner + begin);
        }
        const HostRowParams gu_params{
            job.slab + layout_.gate_up_at,
            layout_.gate_up_scale_at >= 0 ? (job.slab + layout_.gate_up_scale_at) : nullptr,
            layout_.gate_up_zp_at >= 0 ? (job.slab + layout_.gate_up_zp_at) : nullptr,
            hidden,
            layout_.group_size,
            layout_.zp_offset,
            layout_.compute_dtype,
            layout_.gate_up_global_scale,
        };
        rows_kernel_(gu_params, begin, end, job.x, gates, job.rows);
        rows_kernel_(gu_params, inner + begin, inner + end, job.x, ups, job.rows);
        for (int32_t m = 0; m < job.rows; ++m) {
            for (int32_t i = 0; i < count; ++i) {
                const float g = gate[m][i];
                const float value = (g * (1.0f / (1.0f + expf(-g)))) * up[m][i];
                act[m][begin + i] = host_round_act_elem(value, layout_.compute_dtype);
            }
        }
        return;
    }

    const int32_t begin = (unit % each) * kDownUnit;
    const int32_t end = std::min(begin + kDownUnit, hidden);
    const int32_t count = end - begin;
    float value[kMaxExpertRows][kDownUnit];
    float* values[kMaxExpertRows];
    for (int32_t m = 0; m < job.rows; ++m) {
        values[m] = value[m] - begin;
    }
    const HostRowParams dn_params{
        job.slab + layout_.down_at,
        layout_.down_scale_at >= 0 ? (job.slab + layout_.down_scale_at) : nullptr,
        layout_.down_zp_at >= 0 ? (job.slab + layout_.down_zp_at) : nullptr,
        inner,
        layout_.group_size,
        layout_.zp_offset,
        layout_.compute_dtype,
        layout_.down_global_scale,
    };
    rows_kernel_(dn_params, begin, end, act, values, job.rows);
    for (int32_t m = 0; m < job.rows; ++m) {
        for (int32_t i = 0; i < count; ++i) {
            host_store_act_elem(job.out[m], begin + i, value[m][i], layout_.compute_dtype);
        }
    }
}

void HostExperts::run_phase(int32_t phase, int32_t units, Poll poll, void* context) {
    phase_ = phase;
    done_.store(0, std::memory_order_relaxed);
    epoch_ += 1;
    ticket_.store(pack(epoch_, units), std::memory_order_release);
    while (take_unit()) {
        if (poll != nullptr) {
            poll(context);
        }
    }
    while (done_.load(std::memory_order_acquire) < units) {
        cpu_relax();
    }
}

void HostExperts::reserve(int32_t count) {
    const size_t needed = static_cast<size_t>(count) * kMaxExpertRows * layout_.inner;
    if (act_.size() < needed) {
        act_.resize(needed);
    }
}

void HostExperts::run(const ExpertJob* jobs, int32_t count, Poll poll, void* context) {
    if (count <= 0) {
        return;
    }
    reserve(count);
    jobs_ = jobs;
    const int32_t inner_units = (layout_.inner + kInnerUnit - 1) / kInnerUnit;
    const int32_t down_units = (layout_.hidden + kDownUnit - 1) / kDownUnit;
    run_phase(0, count * inner_units, poll, context);
    run_phase(1, count * down_units, poll, context);
}

}  // namespace ayaka

extern "C" {

AYAKA_API void* ayaka_host_experts_create(
    int32_t hidden,
    int32_t inner,
    int64_t gate_up_at,
    int64_t down_at,
    int64_t gate_up_scale_at,
    int64_t down_scale_at,
    int32_t threads
) {
    if (hidden <= 0 || inner <= 0 || hidden % ayaka::kBlock != 0 || inner % ayaka::kBlock != 0 ||
        threads <= 0) {
        return nullptr;
    }
    const ayaka::ExpertLayout layout{
        hidden, inner, gate_up_at, down_at, gate_up_scale_at, down_scale_at
    };
    return new (std::nothrow) ayaka::HostExperts(layout, threads);
}

AYAKA_API void* ayaka_host_experts_create_v2(
    const AyakaExpertLayoutV2* layout,
    int32_t threads
) {
    if (layout == nullptr || threads <= 0 || !ayaka::validate_layout_v2(*layout)) {
        return nullptr;
    }
    return new (std::nothrow) ayaka::HostExperts(*layout, threads);
}

AYAKA_API void ayaka_host_experts_destroy(void* handle) {
    delete reinterpret_cast<ayaka::HostExperts*>(handle);
}

AYAKA_API int32_t ayaka_host_experts_run_v2(
    void* handle,
    const void* const* slabs,
    int32_t experts,
    const void* x,
    int32_t rows,
    void* out
) {
    if (!handle || !slabs || !x || !out || experts < 0 || rows <= 0 ||
        rows > ayaka::kMaxExpertRows) {
        return -1;
    }
    auto* host = reinterpret_cast<ayaka::HostExperts*>(handle);
    const int32_t hidden = host->layout().hidden;
    const int32_t dtype = host->layout().compute_dtype;
    const int64_t elem_bytes = ayaka::host_act_elem_bytes(dtype);
    std::vector<float> wide(static_cast<size_t>(rows) * hidden);
    for (size_t i = 0; i < wide.size(); ++i) {
        wide[i] = ayaka::host_load_act_elem(x, static_cast<int64_t>(i), dtype);
    }
    auto* out_bytes = reinterpret_cast<uint8_t*>(out);
    std::vector<ayaka::ExpertJob> jobs(static_cast<size_t>(experts));
    for (int32_t e = 0; e < experts; ++e) {
        jobs[e].slab = reinterpret_cast<const uint8_t*>(slabs[e]);
        jobs[e].rows = rows;
        for (int32_t m = 0; m < rows; ++m) {
            jobs[e].x[m] = wide.data() + static_cast<int64_t>(m) * hidden;
            jobs[e].out[m] =
                out_bytes + (static_cast<int64_t>(e) * rows + m) * hidden * elem_bytes;
        }
    }
    host->enter();
    host->run(jobs.data(), experts);
    host->leave();
    return 0;
}

AYAKA_API int32_t ayaka_host_experts_run(
    void* handle,
    const void* const* slabs,
    int32_t experts,
    const uint16_t* x,
    int32_t rows,
    uint16_t* out
) {
    return ayaka_host_experts_run_v2(handle, slabs, experts, x, rows, out);
}

}  // extern "C"
