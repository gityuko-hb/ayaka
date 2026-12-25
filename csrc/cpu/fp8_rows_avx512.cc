/*
 * float8_e4m3fn matrix rows times float32 vectors, AVX-512F/BW.
 * Compiled with /arch:AVX512 or -mavx512f -mavx512bw; chosen at run time.
 */

#include "host_experts.h"

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>

namespace ayaka {

namespace {

// 32 E4M3 bytes as float32 / 256: moved into the exponent and mantissa of a float16, whose bias is
// larger by 8. The conversion takes subnormal numbers at full speed.
inline void decode(const uint8_t* p, __m512& low, __m512& high) {
    const __m512i wide =
        _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)));
    const __m512i half =
        _mm512_and_si512(_mm512_slli_epi16(wide, 7), _mm512_set1_epi16(static_cast<short>(0xBF80)));
    low = _mm512_cvtph_ps(_mm512_castsi512_si256(half));
    high = _mm512_cvtph_ps(_mm512_extracti64x4_epi64(half, 1));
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
        __m512 total[M];
        for (int m = 0; m < M; ++m) {
            total[m] = _mm512_setzero_ps();
        }
        for (int32_t b = 0; b < blocks; ++b) {
            const int32_t at = b * kBlock;
            _mm_prefetch(reinterpret_cast<const char*>(row + at + 1024), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(row + at + 1088), _MM_HINT_T0);
            __m512 v[8];
            for (int i = 0; i < 4; ++i) {
                decode(row + at + 32 * i, v[2 * i], v[2 * i + 1]);
            }
            const __m512 factor = _mm512_set1_ps(scale[b] * 256.0f);
            for (int m = 0; m < M; ++m) {
                const float* in = x[m] + at;
                __m512 even = _mm512_mul_ps(v[0], _mm512_loadu_ps(in));
                __m512 odd = _mm512_mul_ps(v[1], _mm512_loadu_ps(in + 16));
                even = _mm512_fmadd_ps(v[2], _mm512_loadu_ps(in + 32), even);
                odd = _mm512_fmadd_ps(v[3], _mm512_loadu_ps(in + 48), odd);
                even = _mm512_fmadd_ps(v[4], _mm512_loadu_ps(in + 64), even);
                odd = _mm512_fmadd_ps(v[5], _mm512_loadu_ps(in + 80), odd);
                even = _mm512_fmadd_ps(v[6], _mm512_loadu_ps(in + 96), even);
                odd = _mm512_fmadd_ps(v[7], _mm512_loadu_ps(in + 112), odd);
                total[m] = _mm512_fmadd_ps(_mm512_add_ps(even, odd), factor, total[m]);
            }
        }
        for (int m = 0; m < M; ++m) {
            out[m][n] = _mm512_reduce_add_ps(total[m]);
        }
    }
}

}  // namespace

void fp8_rows_avx512(
    const uint8_t* w,
    const float* scales,
    int32_t columns,
    int32_t begin,
    int32_t end,
    const float* const* x,
    float* const* out,
    int32_t rows
) {
    for (; rows >= 4; rows -= 4, x += 4, out += 4) {
        rows_of<4>(w, scales, columns, begin, end, x, out);
    }
    if (rows == 3) {
        rows_of<3>(w, scales, columns, begin, end, x, out);
    } else if (rows == 2) {
        rows_of<2>(w, scales, columns, begin, end, x, out);
    } else if (rows == 1) {
        rows_of<1>(w, scales, columns, begin, end, x, out);
    }
}

}  // namespace ayaka

#endif
