/*
 * Ayaka Wave P3: AVX-512F Zero-Copy BF16 GEMV & 16-Wide In-Register LUT-3 CPU Linear Kernels.
 * Compiled with /arch:AVX512 (MSVC) or -mavx512f -mfma (GCC/Clang); dispatched via runtime CPUID.
 */

#include "simd_gemm_internal.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#include <string.h>

namespace ayaka_cpu {

static inline float bf16_to_f32_s(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

static inline __m512 load_bf16x16_as_f32(const uint16_t* p) {
    __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16);
    return _mm512_castsi512_ps(u32);
}

void bf16_gemv_rows_avx512(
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
    const int32_t k_vec32 = K & ~31;
    const int32_t k_vec16 = K & ~15;

    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint16_t* w_row = w_bf16 + static_cast<int64_t>(n) * K;
        const float b = bias ? bias[n] : 0.0f;

        int32_t m = 0;
        // 4-row M-tiling: stream each BF16 weight cache line once, reuse across 4 rows.
        for (; m + 3 < M; m += 4) {
            const float* x0 = x + static_cast<int64_t>(m + 0) * K;
            const float* x1 = x + static_cast<int64_t>(m + 1) * K;
            const float* x2 = x + static_cast<int64_t>(m + 2) * K;
            const float* x3 = x + static_cast<int64_t>(m + 3) * K;
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            __m512 a2 = _mm512_setzero_ps();
            __m512 a3 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k < k_vec32; k += 32) {
                __m512 w0 = load_bf16x16_as_f32(w_row + k);
                __m512 w1 = load_bf16x16_as_f32(w_row + k + 16);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), w0, a0);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k + 16), w1, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k), w0, a1);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k + 16), w1, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k), w0, a2);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k + 16), w1, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k), w0, a3);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k + 16), w1, a3);
            }
            for (; k < k_vec16; k += 16) {
                __m512 w0 = load_bf16x16_as_f32(w_row + k);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), w0, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k), w0, a1);
                a2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k), w0, a2);
                a3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k), w0, a3);
            }
            float s0 = _mm512_reduce_add_ps(a0) + b;
            float s1 = _mm512_reduce_add_ps(a1) + b;
            float s2 = _mm512_reduce_add_ps(a2) + b;
            float s3 = _mm512_reduce_add_ps(a3) + b;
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
            __m512 a0 = _mm512_setzero_ps();
            __m512 a1 = _mm512_setzero_ps();
            int32_t k = 0;
            for (; k < k_vec32; k += 32) {
                __m512 w0 = load_bf16x16_as_f32(w_row + k);
                __m512 w1 = load_bf16x16_as_f32(w_row + k + 16);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), w0, a0);
                a1 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k + 16), w1, a1);
            }
            for (; k < k_vec16; k += 16) {
                __m512 w0 = load_bf16x16_as_f32(w_row + k);
                a0 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), w0, a0);
            }
            float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1)) + b;
            for (; k < K; ++k) {
                s += xm[k] * bf16_to_f32_s(w_row[k]);
            }
            out[static_cast<int64_t>(m) * N + n] = s;
        }
    }
}

void lut3_linear_rows_avx512(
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

    // Duplicate 8-entry LUT into both halves of a 16-lane ZMM register for single-instruction vpermps.
    float lut16[16];
    for (int i = 0; i < 8; ++i) {
        lut16[i] = lut[i];
        lut16[i + 8] = lut[i];
    }
    const __m512 lut_vec = _mm512_loadu_ps(lut16);
    const __m512i mask7 = _mm512_set1_epi32(7);
    const __m512i sh_lo = _mm512_set_epi32(
        13, 10, 7, 4, 1, 0, 27, 24, 21, 18, 15, 12, 9, 6, 3, 0);
    const __m512i sh_hi = _mm512_set_epi32(
        29, 26, 23, 20, 17, 14, 11, 8, 5, 2, 0, 28, 25, 22, 19, 16);
    // Bitmasks for blending w0/w01/w1 (lo 16 lanes) and w1/w12/w2 (hi 16 lanes)
    const __mmask16 mask_w1_lo = 0xF800u;   // lanes 11..15
    const __mmask16 mask_w01 = 0x0400u;     // lane 10
    const __mmask16 mask_w2_hi = 0xFFC0u;   // lanes 6..15 (elems 22..31)
    const __mmask16 mask_w12 = 0x0020u;     // lane 5 (elem 21)

    for (int32_t n = n_begin; n < n_end; ++n) {
        const uint32_t* qw_row = qweight + static_cast<int64_t>(n) * num_packs * 3;
        const float* sc_row = scales + static_cast<int64_t>(n) * num_groups;
        const float b = bias ? bias[n] : 0.0f;

        for (int32_t m = 0; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            __m512 total = _mm512_setzero_ps();

            for (int32_t g = 0; g < num_groups; ++g) {
                __m512 grp_acc = _mm512_setzero_ps();
                const int32_t p_start = g * packs_per_group;
                const int32_t p_end = p_start + packs_per_group;
                for (int32_t p = p_start; p < p_end; ++p) {
                    const uint32_t w0 = qw_row[p * 3 + 0];
                    const uint32_t w1 = qw_row[p * 3 + 1];
                    const uint32_t w2 = qw_row[p * 3 + 2];
                    const uint32_t w01 = (w0 >> 30) | (w1 << 2);
                    const uint32_t w12 = (w1 >> 31) | (w2 << 1);
                    const int32_t k0 = p * 32;

                    // 16 elements 0..15 in ONE vpermps!
                    __m512i src_lo = _mm512_set1_epi32(static_cast<int>(w0));
                    src_lo = _mm512_mask_set1_epi32(src_lo, mask_w01, static_cast<int>(w01));
                    src_lo = _mm512_mask_set1_epi32(src_lo, mask_w1_lo, static_cast<int>(w1));
                    __m512i idx_lo = _mm512_and_si512(_mm512_srlv_epi32(src_lo, sh_lo), mask7);
                    __m512 v_lo = _mm512_permutexvar_ps(idx_lo, lut_vec);
                    grp_acc = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k0), v_lo, grp_acc);

                    // 16 elements 16..31 in ONE vpermps!
                    __m512i src_hi = _mm512_set1_epi32(static_cast<int>(w1));
                    src_hi = _mm512_mask_set1_epi32(src_hi, mask_w12, static_cast<int>(w12));
                    src_hi = _mm512_mask_set1_epi32(src_hi, mask_w2_hi, static_cast<int>(w2));
                    __m512i idx_hi = _mm512_and_si512(_mm512_srlv_epi32(src_hi, sh_hi), mask7);
                    __m512 v_hi = _mm512_permutexvar_ps(idx_hi, lut_vec);
                    grp_acc = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k0 + 16), v_hi, grp_acc);
                }
                total = _mm512_fmadd_ps(grp_acc, _mm512_set1_ps(sc_row[g]), total);
            }
            out[static_cast<int64_t>(m) * N + n] = _mm512_reduce_add_ps(total) + b;
        }
    }
}

static inline __m512 load_fp8x16_as_f32(const uint8_t* p, const float* lut) {
    __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    __m512i idx = _mm512_cvtepu8_epi32(raw);
    return _mm512_i32gather_ps(idx, lut, 4);
}

void fp8_block128_gemv_rows_avx512(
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

        int32_t m = 0;
        // 4-row M-tiling: stream each 1-byte FP8 weight cache line once across 4 rows.
        for (; m + 3 < M; m += 4) {
            const float* x0 = x + static_cast<int64_t>(m + 0) * K;
            const float* x1 = x + static_cast<int64_t>(m + 1) * K;
            const float* x2 = x + static_cast<int64_t>(m + 2) * K;
            const float* x3 = x + static_cast<int64_t>(m + 3) * K;
            __m512 t0 = _mm512_setzero_ps();
            __m512 t1 = _mm512_setzero_ps();
            __m512 t2 = _mm512_setzero_ps();
            __m512 t3 = _mm512_setzero_ps();
            float s_rem0 = 0.0f, s_rem1 = 0.0f, s_rem2 = 0.0f, s_rem3 = 0.0f;

            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                const int32_t k_start = kb * 128;
                const int32_t k_end = (k_start + 128 < K) ? (k_start + 128) : K;
                const int32_t k_vec32 = k_start + ((k_end - k_start) & ~31);
                const int32_t k_vec16 = k_start + ((k_end - k_start) & ~15);
                const __m512 sc = _mm512_set1_ps(sc_row[kb]);
                __m512 g0 = _mm512_setzero_ps();
                __m512 g1 = _mm512_setzero_ps();
                __m512 g2 = _mm512_setzero_ps();
                __m512 g3 = _mm512_setzero_ps();
                int32_t k = k_start;
                for (; k < k_vec32; k += 32) {
                    __m512 w0 = load_fp8x16_as_f32(w_row + k, lut);
                    __m512 w1 = load_fp8x16_as_f32(w_row + k + 16, lut);
                    g0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), w0, g0);
                    g0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k + 16), w1, g0);
                    g1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k), w0, g1);
                    g1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k + 16), w1, g1);
                    g2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k), w0, g2);
                    g2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k + 16), w1, g2);
                    g3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k), w0, g3);
                    g3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k + 16), w1, g3);
                }
                for (; k < k_vec16; k += 16) {
                    __m512 w0 = load_fp8x16_as_f32(w_row + k, lut);
                    g0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0 + k), w0, g0);
                    g1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1 + k), w0, g1);
                    g2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2 + k), w0, g2);
                    g3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3 + k), w0, g3);
                }
                t0 = _mm512_fmadd_ps(g0, sc, t0);
                t1 = _mm512_fmadd_ps(g1, sc, t1);
                t2 = _mm512_fmadd_ps(g2, sc, t2);
                t3 = _mm512_fmadd_ps(g3, sc, t3);
                if (k < k_end) {
                    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
                    for (; k < k_end; ++k) {
                        const float wv = lut[w_row[k]];
                        r0 += x0[k] * wv;
                        r1 += x1[k] * wv;
                        r2 += x2[k] * wv;
                        r3 += x3[k] * wv;
                    }
                    s_rem0 += r0 * sc_row[kb];
                    s_rem1 += r1 * sc_row[kb];
                    s_rem2 += r2 * sc_row[kb];
                    s_rem3 += r3 * sc_row[kb];
                }
            }
            out[static_cast<int64_t>(m + 0) * N + n] = _mm512_reduce_add_ps(t0) + s_rem0 + b;
            out[static_cast<int64_t>(m + 1) * N + n] = _mm512_reduce_add_ps(t1) + s_rem1 + b;
            out[static_cast<int64_t>(m + 2) * N + n] = _mm512_reduce_add_ps(t2) + s_rem2 + b;
            out[static_cast<int64_t>(m + 3) * N + n] = _mm512_reduce_add_ps(t3) + s_rem3 + b;
        }
        for (; m < M; ++m) {
            const float* xm = x + static_cast<int64_t>(m) * K;
            __m512 total = _mm512_setzero_ps();
            float s_rem = 0.0f;
            for (int32_t kb = 0; kb < k_blocks; ++kb) {
                const int32_t k_start = kb * 128;
                const int32_t k_end = (k_start + 128 < K) ? (k_start + 128) : K;
                const int32_t k_vec32 = k_start + ((k_end - k_start) & ~31);
                const int32_t k_vec16 = k_start + ((k_end - k_start) & ~15);
                __m512 g0 = _mm512_setzero_ps();
                __m512 g1 = _mm512_setzero_ps();
                int32_t k = k_start;
                for (; k < k_vec32; k += 32) {
                    __m512 w0 = load_fp8x16_as_f32(w_row + k, lut);
                    __m512 w1 = load_fp8x16_as_f32(w_row + k + 16, lut);
                    g0 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), w0, g0);
                    g1 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k + 16), w1, g1);
                }
                for (; k < k_vec16; k += 16) {
                    __m512 w0 = load_fp8x16_as_f32(w_row + k, lut);
                    g0 = _mm512_fmadd_ps(_mm512_loadu_ps(xm + k), w0, g0);
                }
                total = _mm512_fmadd_ps(_mm512_add_ps(g0, g1), _mm512_set1_ps(sc_row[kb]), total);
                if (k < k_end) {
                    float rem = 0.0f;
                    for (; k < k_end; ++k) {
                        rem += xm[k] * lut[w_row[k]];
                    }
                    s_rem += rem * sc_row[kb];
                }
            }
            out[static_cast<int64_t>(m) * N + n] = _mm512_reduce_add_ps(total) + s_rem + b;
        }
    }
}

}  // namespace ayaka_cpu

#endif
