/*
 * FP32, BF16, and FP16 matrix rows times float32 vectors, AVX2 + FMA + F16C.
 * Compiled with /arch:AVX2 or -mavx2 -mfma -mf16c; chosen at run time.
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

inline __m256 load_bf16x8(const uint16_t* p) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
}

inline __m256 load_fp16x8(const uint16_t* p) {
    const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_cvtph_ps(raw);
}

template <int M>
void fp32_rows_of(
    const float* w,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t vec16 = columns & ~15;
    const int32_t vec8 = columns & ~7;
    for (int32_t n = begin; n < end; ++n) {
        const float* row = w + static_cast<int64_t>(n) * columns;
        __m256 even[M];
        __m256 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm256_setzero_ps();
            odd[m] = _mm256_setzero_ps();
        }
        int32_t k = 0;
        for (; k < vec16; k += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(row + k + 256), _MM_HINT_T0);
            const __m256 w0 = _mm256_loadu_ps(row + k);
            const __m256 w1 = _mm256_loadu_ps(row + k + 8);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[m] + k), even[m]);
                odd[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[m] + k + 8), odd[m]);
            }
        }
        for (; k < vec8; k += 8) {
            const __m256 w0 = _mm256_loadu_ps(row + k);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[m] + k), even[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float total = hsum256(_mm256_add_ps(even[m], odd[m]));
            for (int32_t j = k; j < columns; ++j) {
                total += row[j] * x[m][j];
            }
            out[m][n] = total;
        }
    }
}

template <int M, bool IsBF16>
void half_rows_of(
    const uint16_t* w,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t vec16 = columns & ~15;
    const int32_t vec8 = columns & ~7;
    const int32_t dtype = IsBF16 ? AYAKA_DTYPE_BF16 : AYAKA_DTYPE_FP16;
    for (int32_t n = begin; n < end; ++n) {
        const uint16_t* row = w + static_cast<int64_t>(n) * columns;
        __m256 even[M];
        __m256 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm256_setzero_ps();
            odd[m] = _mm256_setzero_ps();
        }
        int32_t k = 0;
        for (; k < vec16; k += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(row + k + 512), _MM_HINT_T0);
            const __m256 w0 = IsBF16 ? load_bf16x8(row + k) : load_fp16x8(row + k);
            const __m256 w1 = IsBF16 ? load_bf16x8(row + k + 8) : load_fp16x8(row + k + 8);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[m] + k), even[m]);
                odd[m] = _mm256_fmadd_ps(w1, _mm256_loadu_ps(x[m] + k + 8), odd[m]);
            }
        }
        for (; k < vec8; k += 8) {
            const __m256 w0 = IsBF16 ? load_bf16x8(row + k) : load_fp16x8(row + k);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_fmadd_ps(w0, _mm256_loadu_ps(x[m] + k), even[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float total = hsum256(_mm256_add_ps(even[m], odd[m]));
            for (int32_t j = k; j < columns; ++j) {
                total += host_load_act_elem(row, j, dtype) * x[m][j];
            }
            out[m][n] = total;
        }
    }
}

}  // namespace

void fp32_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const float*>(params.w);
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        fp32_rows_of<2>(w, params.columns, begin, end, x, out);
    }
    if (rows == 1) {
        fp32_rows_of<1>(w, params.columns, begin, end, x, out);
    }
}

void bf16_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        half_rows_of<2, true>(w, params.columns, begin, end, x, out);
    }
    if (rows == 1) {
        half_rows_of<1, true>(w, params.columns, begin, end, x, out);
    }
}

void fp16_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        half_rows_of<2, false>(w, params.columns, begin, end, x, out);
    }
    if (rows == 1) {
        half_rows_of<1, false>(w, params.columns, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
