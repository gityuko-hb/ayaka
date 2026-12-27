/*
 * MXFP4 (E2M1 + UE8M0 block-32) and NVFP4 (E2M1 + FP8-E4M3FN block-16 + FP32 global_scale)
 * matrix rows times float32 vectors, AVX-512F/BW.
 *
 * Uses a single-register 16-entry ZMM LUT (_mm512_permutexvar_ps) for exact branchless
 * E2M1 -> FP32 decoding (16 weights per instruction, zero activation quantization error).
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <math.h>

#include <array>

namespace ayaka {

namespace {

alignas(64) constexpr float kE2M1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

const float* ue8m0_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 255; ++i) {
            t[i] = ldexpf(1.0f, i - 127);
        }
        // Index 255 (2^128) handled as * 2^127 * 2.0f in the rare path.
        t[255] = ldexpf(1.0f, 127);
        return t;
    }();
    return table.data();
}

const float* e4m3_scale_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int v = 0; v < 256; ++v) {
            const int exp = (v >> 3) & 15;
            const int man = v & 7;
            if (exp == 15 && man == 7) {
                t[v] = 0.0f;
                continue;
            }
            const float val = exp == 0 ? ldexpf(static_cast<float>(man), -9)
                                       : ldexpf(static_cast<float>(8 + man), exp - 10);
            t[v] = (v & 0x80) ? -val : val;
        }
        return t;
    }();
    return table.data();
}

inline void decode32_e2m1(const uint8_t* p, const __m512 lut, __m512& w0, __m512& w1) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
    w0 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(q0), lut);
    w1 = _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(q1), lut);
}

inline __m512 decode16_e2m1(const uint8_t* p, const __m512 lut) {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
    return _mm512_permutexvar_ps(_mm512_cvtepu8_epi32(q0), lut);
}

template <int M>
void mxfp4_rows_of(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t columns = params.columns;
    const int32_t num_blocks = columns / 32;
    const int32_t row_bytes = columns / 2;
    const auto* scales = reinterpret_cast<const uint8_t*>(params.scales);
    const float* exp_tbl = ue8m0_table();
    const __m512 lut = _mm512_load_ps(kE2M1Lut);

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * num_blocks;
        __m512 total[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm512_setzero_ps();
        }
        for (int32_t b = 0; b < num_blocks; ++b) {
            const uint8_t* bp = row + static_cast<int64_t>(b) * 16;
            _mm_prefetch(reinterpret_cast<const char*>(bp + 512), _MM_HINT_T0);
            __m512 w0, w1;
            decode32_e2m1(bp, lut, w0, w1);
            const uint8_t sc_byte = sc_row[b];
            const __m512 sc = _mm512_set1_ps(exp_tbl[sc_byte]);
            const int32_t k0 = b * 32;
            if (sc_byte != 255) {
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k0;
                    const __m512 part = _mm512_fmadd_ps(
                        w1, _mm512_loadu_ps(xm + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xm))
                    );
                    total[m] = _mm512_fmadd_ps(part, sc, total[m]);
                }
            } else {
                const __m512 two = _mm512_set1_ps(2.0f);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k0;
                    const __m512 part = _mm512_fmadd_ps(
                        w1, _mm512_loadu_ps(xm + 16), _mm512_mul_ps(w0, _mm512_loadu_ps(xm))
                    );
                    total[m] = _mm512_fmadd_ps(_mm512_mul_ps(part, sc), two, total[m]);
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = _mm512_reduce_add_ps(total[m]);
        }
    }
}

template <int M>
void nvfp4_rows_of(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t columns = params.columns;
    const int32_t num_blocks = columns / 16;
    const int32_t row_bytes = columns / 2;
    const auto* scales = reinterpret_cast<const uint8_t*>(params.scales);
    const float* fp8_tbl = e4m3_scale_table();
    const float gscale = params.global_scale;
    const __m512 lut = _mm512_load_ps(kE2M1Lut);

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * num_blocks;
        __m512 even[M];
        __m512 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm512_setzero_ps();
            odd[m] = _mm512_setzero_ps();
        }
        int32_t b = 0;
        for (; b + 1 < num_blocks; b += 2) {
            const uint8_t* bp = row + static_cast<int64_t>(b) * 8;
            _mm_prefetch(reinterpret_cast<const char*>(bp + 512), _MM_HINT_T0);
            __m512 w0, w1;
            decode32_e2m1(bp, lut, w0, w1);
            const __m512 s0 = _mm512_set1_ps(fp8_tbl[sc_row[b]]);
            const __m512 s1 = _mm512_set1_ps(fp8_tbl[sc_row[b + 1]]);
            const __m512 ws0 = _mm512_mul_ps(w0, s0);
            const __m512 ws1 = _mm512_mul_ps(w1, s1);
            const int32_t k0 = b * 16;
            for (int m = 0; m < M; ++m) {
                const float* xm = x[m] + k0;
                even[m] = _mm512_fmadd_ps(ws0, _mm512_loadu_ps(xm), even[m]);
                odd[m] = _mm512_fmadd_ps(ws1, _mm512_loadu_ps(xm + 16), odd[m]);
            }
        }
        if (b < num_blocks) {
            const __m512 w0 = decode16_e2m1(row + static_cast<int64_t>(b) * 8, lut);
            const __m512 ws0 = _mm512_mul_ps(w0, _mm512_set1_ps(fp8_tbl[sc_row[b]]));
            const int32_t k0 = b * 16;
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_fmadd_ps(ws0, _mm512_loadu_ps(x[m] + k0), even[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = _mm512_reduce_add_ps(_mm512_add_ps(even[m], odd[m])) * gscale;
        }
    }
}

}  // namespace

void mxfp4_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        mxfp4_rows_of<4>(params, begin, end, x, out);
    }
    if (rows == 3) {
        mxfp4_rows_of<3>(params, begin, end, x, out);
    } else if (rows == 2) {
        mxfp4_rows_of<2>(params, begin, end, x, out);
    } else if (rows == 1) {
        mxfp4_rows_of<1>(params, begin, end, x, out);
    }
}

void nvfp4_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        nvfp4_rows_of<4>(params, begin, end, x, out);
    }
    if (rows == 3) {
        nvfp4_rows_of<3>(params, begin, end, x, out);
    } else if (rows == 2) {
        nvfp4_rows_of<2>(params, begin, end, x, out);
    } else if (rows == 1) {
        nvfp4_rows_of<1>(params, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
