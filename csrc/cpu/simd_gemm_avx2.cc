/*
 * Ayaka Wave P3: AVX2 + FMA Zero-Copy BF16 GEMV & 3-bit LUT-3 CPU Linear Kernels.
 * Compiled with /arch:AVX2 (MSVC) or -mavx2 -mfma (GCC/Clang); dispatched via runtime CPUID.
 */

#include "simd_gemm_internal.h"

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#include <string.h>

namespace ayaka_cpu {

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}

static inline float bf16_to_f32_s(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline __m256 load_bf16x8_as_f32(const uint16_t* p) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m256i u32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16);
    return _mm256_castsi256_ps(u32);
}

void bf16_gemv_rows_avx2(
    const float* x,
    const uint16_t* w_bf16,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_begin,
    int32_t n_end
) {
    const int32_t k_vec = K & ~15;
    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint16_t* w_row = w_bf16 + static_cast<int64_t>(n) * K;
        const float b = bias ? bias[n] : 0.0f;

        int32_t m = 0;
        // Tile 4 rows of M simultaneously to reuse each streamed weight row 4x in L1.
        for (; m + 3 < M; m += 4) {
            const float* x0 = x + static_cast<int64_t>(m + 0) * K;
            const float* x1 = x + static_cast<int64_t>(m + 1) * K;
            const float* x2 = x + static_cast<int64_t>(m + 2) * K;
            const float* x3 = x + static_cast<int64_t>(m + 3) * K;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps();
            __m256 a3 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k < k_vec; k += 16) {
                __m256 w0 = load_bf16x8_as_f32(w_row + k);
                __m256 w1 = load_bf16x8_as_f32(w_row + k + 8);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k), w0, a0);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + k + 8), w1, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k), w0, a1);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + k + 8), w1, a1);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k), w0, a2);
                a2 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + k + 8), w1, a2);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k), w0, a3);
                a3 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + k + 8), w1, a3);
            }
            float s0 = hsum256_ps(a0) + b;
            float s1 = hsum256_ps(a1) + b;
            float s2 = hsum256_ps(a2) + b;
            float s3 = hsum256_ps(a3) + b;
            for (; k < K; ++k) {
                float wv = bf16_to_f32_s(w_row[k]);
                s0 += x0[k] * wv;
                s1 += x1[k] * wv;
                s2 += x2[k] * wv;
                s3 += x3[k] * wv;
            }
            out[static_cast<int64_t>(m + 0) * N + n] = s0;
            out[static_cast<int64_t>(m + 1) * N + n] = s1;
            out[static_cast<int64_t>(m + 2) * N + n] = s2;
            out[static_cast<int64_t>(m + 3) * N + n] = s3;
        }
        for (; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            __m256 a0 = _mm256_setzero_ps();
            __m256 a1 = _mm256_setzero_ps();
            int32_t k = 0;
            for (; k < k_vec; k += 16) {
                __m256 w0 = load_bf16x8_as_f32(w_row + k);
                __m256 w1 = load_bf16x8_as_f32(w_row + k + 8);
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), w0, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k + 8), w1, a1);
            }
            float s = hsum256_ps(_mm256_add_ps(a0, a1)) + b;
            for (; k < K; ++k) {
                s += xm[k] * bf16_to_f32_s(w_row[k]);
            }
            out[static_cast<int64_t>(m) * N + n] = s;
        }
    }
}

void lut3_linear_rows_avx2(
    const float* x,
    const uint32_t* qweight,
    const float* scales,
    const float* lut,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t group_size,
    int32_t n_begin,
    int32_t n_end
) {
    const int32_t num_packs = K / 32;
    const int32_t num_groups = K / group_size;
    const int32_t packs_per_group = group_size / 32;

    const __m256 lut_vec = _mm256_loadu_ps(lut);
    const __m256i mask7 = _mm256_set1_epi32(7);
    const __m256i sh0 = _mm256_set_epi32(21, 18, 15, 12, 9, 6, 3, 0);
    const __m256i sh1 = _mm256_set_epi32(13, 10, 7, 4, 1, 0, 27, 24);
    const __m256i sh2 = _mm256_set_epi32(5, 2, 0, 28, 25, 22, 19, 16);
    const __m256i sh3 = _mm256_set_epi32(29, 26, 23, 20, 17, 14, 11, 8);

    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint32_t* qw_row = qweight + static_cast<int64_t>(n) * num_packs * 3;
        const float* sc_row = scales + static_cast<int64_t>(n) * num_groups;
        const float b = bias ? bias[n] : 0.0f;

        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            __m256 total = _mm256_setzero_ps();

            for (int32_t g = 0; g < num_groups; ++g) {
                __m256 grp_acc = _mm256_setzero_ps();
                const int32_t p_start = g * packs_per_group;
                const int32_t p_end = p_start + packs_per_group;
                for (int32_t p = p_start; p < p_end; ++p) {
                    const uint32_t w0 = qw_row[p * 3 + 0];
                    const uint32_t w1 = qw_row[p * 3 + 1];
                    const uint32_t w2 = qw_row[p * 3 + 2];
                    const uint32_t w01 = (w0 >> 30) | (w1 << 2);
                    const uint32_t w12 = (w1 >> 31) | (w2 << 1);
                    const int32_t k0 = p * 32;

                    // Elements 0..7 (all in w0)
                    __m256i i0 = _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w0)), sh0), mask7);
                    __m256 v0 = _mm256_permutevar8x32_ps(lut_vec, i0);
                    grp_acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 0), v0, grp_acc);

                    // Elements 8..15: [w0, w0, w01, w1, w1, w1, w1, w1]
                    __m256i src1 = _mm256_set_epi32(
                        static_cast<int>(w1), static_cast<int>(w1), static_cast<int>(w1),
                        static_cast<int>(w1), static_cast<int>(w1), static_cast<int>(w01),
                        static_cast<int>(w0), static_cast<int>(w0));
                    __m256i i1 = _mm256_and_si256(_mm256_srlv_epi32(src1, sh1), mask7);
                    __m256 v1 = _mm256_permutevar8x32_ps(lut_vec, i1);
                    grp_acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 8), v1, grp_acc);

                    // Elements 16..23: [w1, w1, w1, w1, w1, w12, w2, w2]
                    __m256i src2 = _mm256_set_epi32(
                        static_cast<int>(w2), static_cast<int>(w2), static_cast<int>(w12),
                        static_cast<int>(w1), static_cast<int>(w1), static_cast<int>(w1),
                        static_cast<int>(w1), static_cast<int>(w1));
                    __m256i i2 = _mm256_and_si256(_mm256_srlv_epi32(src2, sh2), mask7);
                    __m256 v2 = _mm256_permutevar8x32_ps(lut_vec, i2);
                    grp_acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 16), v2, grp_acc);

                    // Elements 24..31 (all in w2)
                    __m256i i3 = _mm256_and_si256(
                        _mm256_srlv_epi32(_mm256_set1_epi32(static_cast<int>(w2)), sh3), mask7);
                    __m256 v3 = _mm256_permutevar8x32_ps(lut_vec, i3);
                    grp_acc = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k0 + 24), v3, grp_acc);
                }
                total = _mm256_fmadd_ps(grp_acc, _mm256_set1_ps(sc_row[g]), total);
            }
            out[static_cast<int64_t>(m) * N + n] = hsum256_ps(total) + b;
        }
    }
}

static inline __m256 load_fp8x8_as_f32(const uint8_t* p, const float* lut) {
    __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    __m256i idx = _mm256_cvtepu8_epi32(raw);
    return _mm256_i32gather_ps(lut, idx, 4);
}

void fp8_block128_gemv_rows_avx2(
    const float* x,
    const uint8_t* w_fp8,
    const float* scales,
    const float* bias,
    float* out,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t n_begin,
    int32_t n_end
) {
    const float* lut = fp8_e4m3_lut();
    const int32_t k_blocks = (K + 127) / 128;

    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint8_t* w_row = w_fp8 + static_cast<int64_t>(n) * K;
        const float* sc_row = scales + static_cast<int64_t>(n / 128) * k_blocks;
        const float b = bias ? bias[n] : 0.0f;

        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            __m256 total = _mm256_setzero_ps();
            float s_rem = 0.0f;
            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                const int32_t k_start = kb * 128;
                const int32_t k_end = (k_start + 128 < K) ? (k_start + 128) : K;
                const int32_t k_vec16 = k_start + ((k_end - k_start) & ~15);
                const int32_t k_vec8 = k_start + ((k_end - k_start) & ~7);
                __m256 g0 = _mm256_setzero_ps();
                __m256 g1 = _mm256_setzero_ps();
                int32_t k = k_start;
                for (; k < k_vec16; k += 16) {
                    __m256 w0 = load_fp8x8_as_f32(w_row + k, lut);
                    __m256 w1 = load_fp8x8_as_f32(w_row + k + 8, lut);
                    g0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), w0, g0);
                    g1 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k + 8), w1, g1);
                }
                for (; k < k_vec8; k += 8) {
                    __m256 w0 = load_fp8x8_as_f32(w_row + k, lut);
                    g0 = _mm256_fmadd_ps(_mm256_loadu_ps(xm + k), w0, g0);
                }
                total = _mm256_fmadd_ps(_mm256_add_ps(g0, g1), _mm256_set1_ps(sc_row[kb]), total);
                if (k < k_end) {
                    float rem = 0.0f;
                    for (; k < k_end; ++k) {
                        rem += xm[k] * lut[w_row[k]];
                    }
                    s_rem += rem * sc_row[kb];
                }
            }
            out[static_cast<int64_t>(m) * N + n] = hsum256_ps(total) + s_rem + b;
        }
    }
}

}  // namespace ayaka_cpu

#endif
