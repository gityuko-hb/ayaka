/*
 * FP32, BF16, and FP16 matrix rows times float32 vectors, AVX-512F.
 * Compiled with /arch:AVX512 or -mavx512f -mfma; chosen at run time.
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ayaka {

namespace {

inline __m512 load_bf16x16(const uint16_t* p) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}

inline __m512 load_fp16x16(const uint16_t* p) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    return _mm512_cvtph_ps(raw);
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
    const int32_t vec32 = columns & ~31;
    const int32_t vec16 = columns & ~15;
    for (int32_t n = begin; n < end; ++n) {
        const float* row = w + static_cast<int64_t>(n) * columns;
        __m512 even[M];
        __m512 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm512_setzero_ps();
            odd[m] = _mm512_setzero_ps();
        }
        int32_t k = 0;
        for (; k < vec32; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(row + k + 256), _MM_HINT_T0);
            const __m512 w0 = _mm512_loadu_ps(row + k);
            const __m512 w1 = _mm512_loadu_ps(row + k + 16);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x[m] + k), even[m]);
                odd[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x[m] + k + 16), odd[m]);
            }
        }
        for (; k < vec16; k += 16) {
            const __m512 w0 = _mm512_loadu_ps(row + k);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x[m] + k), even[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float total = _mm512_reduce_add_ps(_mm512_add_ps(even[m], odd[m]));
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
    const int32_t vec32 = columns & ~31;
    const int32_t vec16 = columns & ~15;
    const int32_t dtype = IsBF16 ? AYAKA_DTYPE_BF16 : AYAKA_DTYPE_FP16;
    for (int32_t n = begin; n < end; ++n) {
        const uint16_t* row = w + static_cast<int64_t>(n) * columns;
        __m512 even[M];
        __m512 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm512_setzero_ps();
            odd[m] = _mm512_setzero_ps();
        }
        int32_t k = 0;
        for (; k < vec32; k += 32) {
            _mm_prefetch(reinterpret_cast<const char*>(row + k + 512), _MM_HINT_T0);
            const __m512 w0 = IsBF16 ? load_bf16x16(row + k) : load_fp16x16(row + k);
            const __m512 w1 = IsBF16 ? load_bf16x16(row + k + 16) : load_fp16x16(row + k + 16);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x[m] + k), even[m]);
                odd[m] = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x[m] + k + 16), odd[m]);
            }
        }
        for (; k < vec16; k += 16) {
            const __m512 w0 = IsBF16 ? load_bf16x16(row + k) : load_fp16x16(row + k);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x[m] + k), even[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float total = _mm512_reduce_add_ps(_mm512_add_ps(even[m], odd[m]));
            for (int32_t j = k; j < columns; ++j) {
                total += host_load_act_elem(row, j, dtype) * x[m][j];
            }
            out[m][n] = total;
        }
    }
}

}  // namespace

void fp32_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const float*>(params.w);
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        fp32_rows_of<4>(w, params.columns, begin, end, x, out);
    }
    if (rows == 3) {
        fp32_rows_of<3>(w, params.columns, begin, end, x, out);
    } else if (rows == 2) {
        fp32_rows_of<2>(w, params.columns, begin, end, x, out);
    } else if (rows == 1) {
        fp32_rows_of<1>(w, params.columns, begin, end, x, out);
    }
}

void bf16_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        half_rows_of<4, true>(w, params.columns, begin, end, x, out);
    }
    if (rows == 3) {
        half_rows_of<3, true>(w, params.columns, begin, end, x, out);
    } else if (rows == 2) {
        half_rows_of<2, true>(w, params.columns, begin, end, x, out);
    } else if (rows == 1) {
        half_rows_of<1, true>(w, params.columns, begin, end, x, out);
    }
}

void fp16_rows_avx512(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* w = reinterpret_cast<const uint16_t*>(params.w);
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        half_rows_of<4, false>(w, params.columns, begin, end, x, out);
    }
    if (rows == 3) {
        half_rows_of<3, false>(w, params.columns, begin, end, x, out);
    } else if (rows == 2) {
        half_rows_of<2, false>(w, params.columns, begin, end, x, out);
    } else if (rows == 1) {
        half_rows_of<1, false>(w, params.columns, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
