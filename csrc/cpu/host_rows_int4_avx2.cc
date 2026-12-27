/*
 * INT4 packed_k (group symmetric & asymmetric) matrix rows times float32 vectors, AVX2 + FMA.
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ayaka {

namespace {

inline float hsum256(__m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

inline void unpack16_u4_to_f32(const uint8_t* p, const __m256 zp_v, __m256& v0, __m256& v1) {
    const __m128i raw = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const __m128i mask = _mm_set1_epi8(0x0F);
    const __m128i lo = _mm_and_si128(raw, mask);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), mask);
    const __m128i q = _mm_unpacklo_epi8(lo, hi);  // 16 sequential u4 bytes
    v0 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q)), zp_v);
    v1 = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(q, 8))), zp_v);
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
    const int32_t g_vec16 = group_size & ~15;

    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = params.w + static_cast<int64_t>(n) * row_bytes;
        const int64_t scale_base = static_cast<int64_t>(n) * num_groups;
        const uint8_t* zp_row =
            Symmetric ? nullptr : (params.zeros + static_cast<int64_t>(n) * num_groups);

        __m256 total[M];
        float tail_sum[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm256_setzero_ps();
            tail_sum[m] = 0.0f;
        }

        for (int32_t g = 0; g < num_groups; ++g) {
            const int32_t k_base = g * group_size;
            const uint8_t* g_ptr = row + (k_base >> 1);
            _mm_prefetch(reinterpret_cast<const char*>(g_ptr + 512), _MM_HINT_T0);

            const float scale = host_load_act_elem(params.scales, scale_base + g, params.compute_dtype);
            const float zp =
                Symmetric ? 8.0f : static_cast<float>(static_cast<int32_t>(zp_row[g]) + params.zp_offset);
            const __m256 zp_v = _mm256_set1_ps(zp);
            const __m256 sc_v = _mm256_set1_ps(scale);

            __m256 even[M];
            __m256 odd[M];
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_setzero_ps();
                odd[m] = _mm256_setzero_ps();
            }

            int32_t k = 0;
            for (; k < g_vec16; k += 16) {
                __m256 w0, w1;
                unpack16_u4_to_f32(g_ptr + (k >> 1), zp_v, w0, w1);
                for (int m = 0; m < M; ++m) {
                    const float* xm = x[m] + k_base + k;
                    even[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xm), even[m]);
                    odd[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xm + 8), odd[m]);
                }
            }
            for (int m = 0; m < M; ++m) {
                total[m] = _mm256_fmadd_ps(_mm256_add_ps(even[m], odd[m]), sc_v, total[m]);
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
            out[m][n] = hsum256(total[m]) + tail_sum[m];
        }
    }
}

}  // namespace

void int4_sym_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        int4_rows_of<2, true>(params, begin, end, x, out);
    }
    if (rows == 1) {
        int4_rows_of<1, true>(params, begin, end, x, out);
    }
}

void int4_asym_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        int4_rows_of<2, false>(params, begin, end, x, out);
    }
    if (rows == 1) {
        int4_rows_of<1, false>(params, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
