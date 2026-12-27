/*
 * INT4 packed_k (group symmetric & asymmetric) matrix rows times float32 vectors, AVX-512F/BW.
 *
 * Weights are stored row-major as [N, K/8] int32 (sequential little-endian 4-bit nibbles along K,
 * equivalent to [N, K/2] uint8 with low nibble = even k, high nibble = odd k).
 * Scales are [N, K/group_size] in compute_dtype (BF16/FP16/FP32).
 * Asymmetric zero points are [N, K/group_size] uint8 (+ zp_offset).
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ayaka {

namespace {

inline void unpack32_u4_to_f32(const uint8_t* p, const __m512 zp_v, __m512& v0, __m512& v1) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i q0 = _mm_unpacklo_epi8(lo, hi);
    const __m128i q1 = _mm_unpackhi_epi8(lo, hi);
    v0 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q0)), zp_v);
    v1 = _mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(q1)), zp_v);
}

template <int M, bool Symmetric>
void int4_rows_of(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t columns = params.columns;
    const int32_t group_size = params.group_size;
    const int32_t num_groups = columns / group_size;
    const int32_t row_bytes = columns / 2;
    const int32_t g_vec32 = group_size & ~31;

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const int64_t scale_base = static_cast<int64_t>(n) * num_groups;
        const uint8_t* zp_row =
            Symmetric ? nullptr : (params.zeros + static_cast<int64_t>(n) * num_groups);

        __m512 total[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm512_setzero_ps();
        }
        float tail_sum[M];
        for (int m = 0; m < M; ++m) {
            tail_sum[m] = 0.0f;
        }

        for (int32_t g = 0; g < num_groups; ++g) {
            const int32_t k_base = g * group_size;
            const uint8_t* g_ptr = row + (k_base >> 1);
            _mm_prefetch(reinterpret_cast<const char*>(g_ptr + 512), _MM_HINT_T0);

            const float scale = host_load_act_elem(params.scales, scale_base + g, params.compute_dtype);
            const float zp =
                Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(zp_row[g]) + params.zp_offset);
            const __m512 zp_v = _mm512_set1_ps(zp);
            const __m512 sc_v = _mm512_set1_ps(scale);

            __m512 even[M];
            __m512 odd[M];
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_setzero_ps();
                odd[m] = _mm512_setzero_ps();
            }

            int32_t k = 0;
            for (; k < g_vec32; k += 32) {
                __m512 w0, w1;
                unpack32_u4_to_f32(g_ptr + (k >> 1), zp_v, w0, w1);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k_base + k;
                    even[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(xm), even[m]);
                    odd[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(xm + 16), odd[m]);
                }
            }
            for (int m = 0; m < M; ++m) {
                total[m] = _mm512_fmadd_ps(_mm512_add_ps(even[m], odd[m]), sc_v, total[m]);
            }
            if (k < group_size) {
                for (int m = 0; m < M; ++m) {
                    float part = 0.0f;
                    for (int32_t j = k; j < group_size; j += 2) {
                        const uint8_t byte = g_ptr[j >> 1];
                        const float q0 = static_cast<float>(byte & 0x0Fu) - zp;
                        const float q1 = static_cast<float>(byte >> 4) - zp;
                        part += q0 * x[m][k_base + j] + q1 * x[m][k_base + j + 1];
                    }
                    tail_sum[m] += part * scale;
                }
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = _mm512_reduce_add_ps(total[m]) + tail_sum[m];
        }
    }
}

}  // namespace

void int4_sym_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        int4_rows_of<4, true>(params, begin, end, x, out);
    }
    if (rows == 3) {
        int4_rows_of<3, true>(params, begin, end, x, out);
    } else if (rows == 2) {
        int4_rows_of<2, true>(params, begin, end, x, out);
    } else if (rows == 1) {
        int4_rows_of<1, true>(params, begin, end, x, out);
    }
}

void int4_asym_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        int4_rows_of<4, false>(params, begin, end, x, out);
    }
    if (rows == 3) {
        int4_rows_of<3, false>(params, begin, end, x, out);
    } else if (rows == 2) {
        int4_rows_of<2, false>(params, begin, end, x, out);
    } else if (rows == 1) {
        int4_rows_of<1, false>(params, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
