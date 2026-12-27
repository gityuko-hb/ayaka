/*
 * MXFP4 (E2M1 + UE8M0 block-32) and NVFP4 (E2M1 + FP8-E4M3FN block-16 + FP32 global_scale)
 * matrix rows times float32 vectors, AVX2 + FMA.
 *
 * Uses 8-entry in-register YMM LUT (_mm256_permutevar8x32_ps) for magnitudes + sign-bit XOR.
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <math.h>

#include <array>

namespace ayaka {

namespace {

alignas(32) constexpr float kE2M1PosLut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

inline float hsum256(__m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

const float* ue8m0_table() {
    static const std::array<float, 256> table = [] {
        std::array<float, 256> t{};
        for (int i = 0; i < 255; ++i) {
            t[i] = ldexpf(1.0f, i - 127);
        }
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

inline __m256 decode8_e2m1(__m256i idx, const __m256 pos_lut) {
    const __m256i mag_idx = _mm256_and_si256(idx, _mm256_set1_epi32(7));
    const __m256i sgn = _mm256_slli_epi32(_mm256_and_si256(idx, _mm256_set1_epi32(8)), 28);
    const __m256 mag = _mm256_permutevar8x32_ps(pos_lut, mag_idx);
    return _mm256_xor_ps(mag, _mm256_castsi256_ps(sgn));
}

inline void decode16_e2m1(const uint8_t* p, const __m256 pos_lut, __m256& w0, __m256& w1) {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i q = _mm_unpacklo_epi8(lo, hi);
    w0 = decode8_e2m1(_mm256_cvtepu8_epi32(q), pos_lut);
    w1 = decode8_e2m1(_mm256_cvtepu8_epi32(_mm_srli_si128(q, 8)), pos_lut);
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
    const __m256 pos_lut = _mm256_load_ps(kE2M1PosLut);

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * num_blocks;
        __m256 total[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm256_setzero_ps();
        }
        for (int32_t b = 0; b < num_blocks; ++b) {
            const uint8_t* bp = row + static_cast<int64_t>(b) * 16;
            _mm_prefetch(reinterpret_cast<const char*>(bp + 512), _MM_HINT_T0);
            __m256 w0, w1, w2, w3;
            decode16_e2m1(bp, pos_lut, w0, w1);
            decode16_e2m1(bp + 8, pos_lut, w2, w3);
            const uint8_t sc_byte = sc_row[b];
            const __m256 sc = _mm256_set1_ps(exp_tbl[sc_byte]);
            const int32_t k0 = b * 32;
            if (sc_byte != 255) {
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k0;
                    __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xm));
                    __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xm + 8));
                    p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xm + 16), p0);
                    p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xm + 24), p1);
                    total[m] = _mm256_fmadd_ps(_mm256_add_ps(p0, p1), sc, total[m]);
                }
            } else {
                const __m256 two = _mm256_set1_ps(2.0f);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k0;
                    __m256 p0 = _mm256_mul_ps(w0, _mm256_loadu_ps(xm));
                    __m256 p1 = _mm256_mul_ps(w1, _mm256_loadu_ps(xm + 8));
                    p0 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xm + 16), p0);
                    p1 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xm + 24), p1);
                    total[m] = _mm256_fmadd_ps(
                        _mm256_mul_ps(_mm256_add_ps(p0, p1), sc), two, total[m]
                    );
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = hsum256(total[m]);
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
    const __m256 pos_lut = _mm256_load_ps(kE2M1PosLut);

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const uint8_t* sc_row = scales + static_cast<int64_t>(n) * num_blocks;
        __m256 even[M];
        __m256 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm256_setzero_ps();
            odd[m] = _mm256_setzero_ps();
        }
        for (int32_t b = 0; b < num_blocks; ++b) {
            const uint8_t* bp = row + static_cast<int64_t>(b) * 8;
            _mm_prefetch(reinterpret_cast<const char*>(bp + 512), _MM_HINT_T0);
            __m256 w0, w1;
            decode16_e2m1(bp, pos_lut, w0, w1);
            const __m256 s = _mm256_set1_ps(fp8_tbl[sc_row[b]]);
            const __m256 ws0 = _mm256_mul_ps(w0, s);
            const __m256 ws1 = _mm256_mul_ps(w1, s);
            const int32_t k0 = b * 16;
            for (int m = 0; m < M; ++m) {
                const float* xm = x[m] + k0;
                even[m] = _mm256_fmadd_ps(ws0, _mm256_loadu_ps(xm), even[m]);
                odd[m] = _mm256_fmadd_ps(ws1, _mm256_loadu_ps(xm + 8), odd[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = hsum256(_mm256_add_ps(even[m], odd[m])) * gscale;
        }
    }
}

}  // namespace

void mxfp4_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        mxfp4_rows_of<2>(params, begin, end, x, out);
    }
    if (rows == 1) {
        mxfp4_rows_of<1>(params, begin, end, x, out);
    }
}

void nvfp4_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        nvfp4_rows_of<2>(params, begin, end, x, out);
    }
    if (rows == 1) {
        nvfp4_rows_of<1>(params, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
