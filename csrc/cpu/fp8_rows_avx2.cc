/*
 * float8_e4m3fn matrix rows times float32 vectors, AVX2 with FMA and F16C.
 * Compiled with /arch:AVX2 or -mavx2 -mfma -mf16c; chosen at run time.
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ayaka {

namespace {

// 16 E4M3 bytes as float32 / 256; see fp8_rows_avx512.cc.
inline void decode(const uint8_t* p, __m256& low, __m256& high) {
    const __m256i wide = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    const __m256i half =
        _mm256_and_si256(_mm256_slli_epi16(wide, 7), _mm256_set1_epi16(static_cast<short>(0xBF80)));
    low = _mm256_cvtph_ps(_mm256_castsi256_si128(half));
    high = _mm256_cvtph_ps(_mm256_extracti128_si256(half, 1));
}

inline float sum(__m256 v) {
    const __m128 four = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 two = _mm_add_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_add_ss(two, _mm_movehdup_ps(two)));
}

template <int M>
void rows_of(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t blocks = columns / kBlock;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = w + static_cast<int64_t>(n) * columns;
        const float* scale = scales + static_cast<int64_t>(n / kBlock) * blocks;
        __m256 total[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm256_setzero_ps();
        }
        for (int32_t b = 0; b < blocks; ++b) {
            const int32_t at = b * kBlock;
            _mm_prefetch(reinterpret_cast<const char*>(row + at + 1024), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(row + at + 1088), _MM_HINT_T0);
            __m256 even[M];
            __m256 odd[M];
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_setzero_ps();
                odd[m] = _mm256_setzero_ps();
            }
            for (int32_t i = 0; i < kBlock; i += 16) {
                __m256 low;
                __m256 high;
                decode(row + at + i, low, high);
                for (int m = 0; m < M; ++m) {
                    even[m] = _mm256_fmadd_ps(low, _mm256_loadu_ps(x[m] + at + i), even[m]);
                    odd[m] = _mm256_fmadd_ps(high, _mm256_loadu_ps(x[m] + at + i + 8), odd[m]);
                }
            }
            const __m256 factor = _mm256_set1_ps(scale[b] * 256.0f);
            for (int m = 0; m < M; ++m) {
                total[m] = _mm256_fmadd_ps(_mm256_add_ps(even[m], odd[m]), factor, total[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = sum(total[m]);
        }
    }
}

}  // namespace

void fp8_rows_avx2(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        rows_of<2>(w, scales, columns, begin, end, x, out);
    }
    if (rows == 1) {
        rows_of<1>(w, scales, columns, begin, end, x, out);
    }
}

namespace {

template <int M>
void channel_rows_of(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out
) {
    const int32_t vec16 = columns & ~15;
    for (int32_t n = begin; n < end; ++n) {
        const uint8_t* row = w + static_cast<int64_t>(n) * columns;
        const float factor = scales[n] * 256.0f;
        __m256 even[M];
        __m256 odd[M];
        for (int m = 0; m < M; ++m) {
            even[m] = _mm256_setzero_ps();
            odd[m] = _mm256_setzero_ps();
        }
        int32_t k = 0;
        for (; k < vec16; k += 16) {
            _mm_prefetch(reinterpret_cast<const char*>(row + k + 512), _MM_HINT_T0);
            __m256 lo, hi;
            decode(row + k, lo, hi);
            for (int m = 0; m < M; ++m) {
                even[m] = _mm256_fmadd_ps(lo, _mm256_loadu_ps(x[m] + k), even[m]);
                odd[m] = _mm256_fmadd_ps(hi, _mm256_loadu_ps(x[m] + k + 8), odd[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            float total = sum(_mm256_add_ps(even[m], odd[m])) * factor;
            if (k < columns) {
                float tail = 0.0f;
                for (int32_t j = k; j < columns; ++j) {
                    const uint8_t v = row[j];
                    const int32_t exp = (v >> 3) & 15;
                    const int32_t man = v & 7;
                    float val = exp == 0 ? static_cast<float>(man) * (1.0f / 512.0f)
                                         : static_cast<float>(8 + man) *
                                               (exp >= 10 ? static_cast<float>(1 << (exp - 10))
                                                          : 1.0f / static_cast<float>(1 << (10 - exp)));
                    if (v & 0x80u) {
                        val = -val;
                    }
                    tail += val * x[m][j];
                }
                total += tail * scales[n];
            }
            out[m][n] = total;
        }
    }
}

}  // namespace

void fp8_channel_rows_avx2(
    const HostRowParams& params,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    const auto* scales = reinterpret_cast<const float*>(params.scales);
    for (; rows >= 2; rows -= 2, x += 2, out += 2) {
        channel_rows_of<2>(params.w, scales, params.columns, begin, end, x, out);
    }
    if (rows == 1) {
        channel_rows_of<1>(params.w, scales, params.columns, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
