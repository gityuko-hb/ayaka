#pragma once

#include <stdint.h>

namespace ayaka_cpu {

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
);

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
);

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
);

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
);

const float* fp8_e4m3_lut();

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
);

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
);

}  // namespace ayaka_cpu
