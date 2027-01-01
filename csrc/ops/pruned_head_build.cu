/*
 * Fused Streaming CUDA Index Builder + Host-UVA Registration Helpers for PrunedHead (PR 4).
 *
 * Replaces Python's multi-pass _index() + _pack_bitplane() + _swizzle_plane() with 1 fused
 * block-per-row CUDA kernel running 2-Stage Block-RHT, 6-step optimal 4-bit quantization,
 * warp-ballot bit-plane packing directly into raw or lane-swizzled plane0..3 (0 duplicate
 * swizzle VRAM!), and exact per-stage OLS + certified radii directly in on-chip SMEM.
 */

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

#include "ayaka_kernels.h"

namespace {

constexpr int32_t kThreads = 256;
constexpr int32_t kWarps = kThreads / 32;
constexpr int32_t kMaxSmemDim = 16384;

constexpr uint32_t kRhtSeed1 = 0x13579BDFu;
constexpr uint32_t kRhtSeed2 = 0x2468ACE1u;

__device__ __forceinline__ float rht_sign(int32_t k, uint32_t seed) {
    uint32_t h = (static_cast<uint32_t>(k) * 0x9E3779B1u) ^ seed;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ void fwht_256(float* s) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    float v = s[tid];
    #pragma unroll
    for (int32_t stride = 1; stride < 32; stride <<= 1) {
        const float other = __shfl_xor_sync(0xFFFFFFFFu, v, stride);
        v = (tid & stride) ? (other - v) : (v + other);
    }
    s[tid] = v;
    __syncthreads();
    #pragma unroll
    for (int32_t stride = 32; stride < 256; stride <<= 1) {
        const float a = s[tid];
        const float b = s[tid ^ stride];
        __syncthreads();
        s[tid] = (tid & stride) ? (b - a) : (a + b);
        __syncthreads();
    }
    s[tid] *= 0.0625f;
    __syncthreads();
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int32_t off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float block_sum_256_bcast(float v, float* s_red, float* s_out) {
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;
    v = warp_sum(v);
    if (lane == 0) s_red[warp] = v;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int32_t i = 0; i < kWarps; ++i) tot += s_red[i];
        *s_out = tot;
    }
    __syncthreads();
    return *s_out;
}

__global__ void pruned_head_build_chunk_kernel(
    const float* __restrict__ residual_raw,
    const float* __restrict__ c_scale,
    const float* __restrict__ slack,
    uint32_t* __restrict__ plane0,
    uint32_t* __restrict__ plane1,
    uint32_t* __restrict__ plane2,
    uint32_t* __restrict__ plane3,
    float4* __restrict__ meta1,
    float4* __restrict__ meta234,
    int32_t row_offset,
    int32_t num_rows,
    int32_t dim,
    int32_t use_rht,
    int32_t planes_tiled,
    float norm_slack
) {
    const int32_t local_r = static_cast<int32_t>(blockIdx.x);
    if (local_r >= num_rows) return;
    const int32_t global_r = row_offset + local_r;
    const int32_t tid = static_cast<int32_t>(threadIdx.x);
    const int32_t warp = tid >> 5;
    const int32_t lane = tid & 31;

    extern __shared__ float s_row[];  // [dim]
    __shared__ float s_wht[256];
    __shared__ float s_red[kWarps];
    __shared__ float s_bcast[8];

    const float* src = residual_raw + static_cast<int64_t>(local_r) * dim;

    // 1. Load residual_raw and optionally run orthogonal 2-Stage Strided Block-RHT (H_256 x 2).
    if (use_rht != 0 && dim >= 256 && (dim & 255) == 0) {
        const int32_t n_blks = dim >> 8;
        if (n_blks == 1) {
            s_wht[tid] = src[tid] * rht_sign(tid, kRhtSeed1);
            __syncthreads();
            fwht_256(s_wht);
            s_row[tid] = s_wht[tid];
            __syncthreads();
        } else {
            // Stage 1: read directly from src -> FWHT-256 -> write transposed into s_row!
            for (int32_t blk = 0; blk < n_blks; ++blk) {
                const int32_t k = blk * 256 + tid;
                s_wht[tid] = src[k] * rht_sign(k, kRhtSeed1);
                __syncthreads();
                fwht_256(s_wht);
                s_row[tid * n_blks + blk] = s_wht[tid];
                __syncthreads();
            }
            // Stage 2: disjoint 256-element blocks in-place in s_row!
            for (int32_t b2 = 0; b2 < n_blks; ++b2) {
                const int32_t k = b2 * 256 + tid;
                s_wht[tid] = s_row[k] * rht_sign(k, kRhtSeed2);
                __syncthreads();
                fwht_256(s_wht);
                s_row[k] = s_wht[tid];
                __syncthreads();
            }
        }
    } else {
        for (int32_t k = tid; k < dim; k += kThreads) {
            s_row[k] = src[k];
        }
        __syncthreads();
    }

    // 2. Compute rad0 and RMS.
    float r_sq_l = 0.0f;
    for (int32_t k = tid; k < dim; k += kThreads) {
        const float v = s_row[k];
        r_sq_l = fmaf(v, v, r_sq_l);
    }
    const float rad0_sq = block_sum_256_bcast(r_sq_l, s_red, &s_bcast[0]);
    const float rad0 = sqrtf(fmaxf(0.0f, rad0_sq));
    const float rms = fmaxf(sqrtf(fmaxf(0.0f, rad0_sq) / static_cast<float>(dim)), 1e-30f);

    // 3. Optimal 4-bit uniform quantization across the 6 candidate step multiples.
    constexpr float kSteps[6] = {0.28f, 0.30f, 0.32f, 0.34f, 0.37f, 0.41f};
    float best_err_sq = INFINITY;
    float best_step4 = 0.0f;
    float best_inv_s = 1.0f / (rms * kSteps[0]);

    #pragma unroll
    for (int32_t si = 0; si < 6; ++si) {
        const float inv_s = 1.0f / (rms * kSteps[si]);
        float rl_l = 0.0f;
        float ll_l = 0.0f;
        for (int32_t k = tid; k < dim; k += kThreads) {
            const float r = s_row[k];
            const float cand = fminf(fmaxf(floorf(r * inv_s + 8.0f), 0.0f), 15.0f);
            const float lev = cand - 7.5f;
            rl_l = fmaf(r, lev, rl_l);
            ll_l = fmaf(lev, lev, ll_l);
        }
        const float rl = block_sum_256_bcast(rl_l, s_red, &s_bcast[0]);
        const float ll = block_sum_256_bcast(ll_l, s_red, &s_bcast[1]);
        const float fitted = (ll > 0.0f) ? (rl / ll) : 0.0f;

        float err_sq_l = 0.0f;
        for (int32_t k = tid; k < dim; k += kThreads) {
            const float r = s_row[k];
            const float cand = fminf(fmaxf(floorf(r * inv_s + 8.0f), 0.0f), 15.0f);
            const float diff = r - fitted * (cand - 7.5f);
            err_sq_l = fmaf(diff, diff, err_sq_l);
        }
        const float err_sq = block_sum_256_bcast(err_sq_l, s_red, &s_bcast[2]);
        if (err_sq < best_err_sq) {
            best_err_sq = err_sq;
            best_step4 = fitted;
            best_inv_s = inv_s;
        }
    }

    // 4. Pack 4 bit-planes via warp ballot directly into raw or lane-swizzled plane0..3
    //    AND accumulate Stage 1/2/3 OLS dot products in the same pass!
    const int32_t words = dim >> 5;
    const int32_t k_tiles = dim >> 8;
    const int32_t tile16 = global_r >> 4;
    const int32_t r_half = (global_r >> 3) & 1;
    const int32_t r_g = global_r & 7;

    float sum_ru3_l = 0.0f;
    float sum_ru2_l = 0.0f;
    float sum_g01_l = 0.0f;
    float sum_rl3_l = 0.0f;
    float sum_l3sq_l = 0.0f;

    for (int32_t w = warp; w < words; w += kWarps) {
        const int32_t k = (w << 5) + lane;
        const float r = s_row[k];
        const int32_t code = static_cast<int32_t>(fminf(fmaxf(floorf(r * best_inv_s + 8.0f), 0.0f), 15.0f));
        const uint32_t b3 = static_cast<uint32_t>((code >> 3) & 1);
        const uint32_t b2 = static_cast<uint32_t>((code >> 2) & 1);
        const uint32_t b1 = static_cast<uint32_t>((code >> 1) & 1);
        const uint32_t b0 = static_cast<uint32_t>(code & 1);

        const uint32_t w0 = __ballot_sync(0xFFFFFFFFu, b3);
        const uint32_t w1 = __ballot_sync(0xFFFFFFFFu, b2);
        const uint32_t w2 = __ballot_sync(0xFFFFFFFFu, b1);
        const uint32_t w3 = __ballot_sync(0xFFFFFFFFu, b0);

        if (lane == 0) {
            int64_t dst_idx;
            if (planes_tiled != 0) {
                const int32_t kt = w >> 3;
                const int32_t w_half = (w >> 2) & 1;
                const int32_t w_t = w & 3;
                const int32_t swiz_lane = (r_g << 2) | w_t;
                const int32_t comp = (w_half << 1) | r_half;
                dst_idx = (((static_cast<int64_t>(tile16) * k_tiles + kt) * 32 + swiz_lane) << 2) | comp;
            } else {
                dst_idx = static_cast<int64_t>(global_r) * words + w;
            }
            plane0[dst_idx] = w0;
            plane1[dst_idx] = w1;
            plane2[dst_idx] = w2;
            plane3[dst_idx] = w3;
        }

        const float u3 = b3 ? 1.0f : -1.0f;
        const float u2 = b2 ? 1.0f : -1.0f;
        const float u1 = b1 ? 1.0f : -1.0f;
        const float lev3 = 4.0f * u3 + 2.0f * u2 + u1;
        sum_ru3_l = fmaf(r, u3, sum_ru3_l);
        sum_ru2_l = fmaf(r, u2, sum_ru2_l);
        sum_g01_l = fmaf(u3, u2, sum_g01_l);
        sum_rl3_l = fmaf(r, lev3, sum_rl3_l);
        sum_l3sq_l = fmaf(lev3, lev3, sum_l3sq_l);
    }

    const float r0 = block_sum_256_bcast(sum_ru3_l, s_red, &s_bcast[0]);
    const float r1 = block_sum_256_bcast(sum_ru2_l, s_red, &s_bcast[1]);
    const float g01 = block_sum_256_bcast(sum_g01_l, s_red, &s_bcast[2]);
    const float rl3 = block_sum_256_bcast(sum_rl3_l, s_red, &s_bcast[3]);
    const float l3sq = block_sum_256_bcast(sum_l3sq_l, s_red, &s_bcast[4]);

    const float fdim = static_cast<float>(dim);
    const float s1 = r0 / fdim;
    const float det = fdim * fdim - g01 * g01;
    const bool valid_det = (det > 1e-6f);
    const float a2 = valid_det ? ((fdim * r0 - g01 * r1) / det) : s1;
    const float b2 = valid_det ? ((fdim * r1 - g01 * r0) / det) : 0.0f;
    const float s3 = (l3sq > 0.0f) ? (rl3 / l3sq) : 0.0f;

    // 5. Compute exact orthogonal radii rad1, rad2, rad3 directly in SMEM.
    float rad1_sq_l = 0.0f;
    float rad2_sq_l = 0.0f;
    float rad3_sq_l = 0.0f;
    for (int32_t k = tid; k < dim; k += kThreads) {
        const float r = s_row[k];
        const int32_t code = static_cast<int32_t>(fminf(fmaxf(floorf(r * best_inv_s + 8.0f), 0.0f), 15.0f));
        const float u3 = ((code >> 3) & 1) ? 1.0f : -1.0f;
        const float u2 = ((code >> 2) & 1) ? 1.0f : -1.0f;
        const float u1 = ((code >> 1) & 1) ? 1.0f : -1.0f;
        const float d1 = r - s1 * u3;
        const float d2 = r - (a2 * u3 + b2 * u2);
        const float d3 = r - s3 * (4.0f * u3 + 2.0f * u2 + u1);
        rad1_sq_l = fmaf(d1, d1, rad1_sq_l);
        rad2_sq_l = fmaf(d2, d2, rad2_sq_l);
        rad3_sq_l = fmaf(d3, d3, rad3_sq_l);
    }
    const float rad1_sq = block_sum_256_bcast(rad1_sq_l, s_red, &s_bcast[0]);
    const float rad2_sq = block_sum_256_bcast(rad2_sq_l, s_red, &s_bcast[1]);
    const float rad3_sq = block_sum_256_bcast(rad3_sq_l, s_red, &s_bcast[2]);

    if (tid == 0) {
        const float rad1 = sqrtf(fmaxf(0.0f, rad1_sq));
        const float rad2 = sqrtf(fmaxf(0.0f, rad2_sq));
        const float rad3 = sqrtf(fmaxf(0.0f, rad3_sq));
        const float rad4 = sqrtf(fmaxf(0.0f, best_err_sq));

        meta1[global_r] = make_float4(c_scale[local_r], s1, norm_slack * rad1, slack[local_r]);
        meta234[static_cast<int64_t>(global_r) * 2] = make_float4(
            a2, b2, norm_slack * rad2, s3
        );
        meta234[static_cast<int64_t>(global_r) * 2 + 1] = make_float4(
            norm_slack * rad3, best_step4, norm_slack * rad4, norm_slack * rad0
        );
    }
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_pruned_head_build_chunk(
    const float* residual_raw,
    const float* c_scale,
    const float* slack,
    uint32_t* plane0,
    uint32_t* plane1,
    uint32_t* plane2,
    uint32_t* plane3,
    float* meta1,
    float* meta234,
    int32_t row_offset,
    int32_t num_rows,
    int32_t vocab,
    int32_t dim,
    int32_t use_rht,
    int32_t planes_tiled,
    float norm_slack,
    void* stream
) {
    if (!residual_raw || !c_scale || !slack || !plane0 || !plane1 || !plane2 || !plane3 ||
        !meta1 || !meta234 || row_offset < 0 || num_rows <= 0 || row_offset + num_rows > vocab ||
        dim <= 0 || (dim & 31) != 0 || dim > kMaxSmemDim ||
        (planes_tiled != 0 && (dim & 255) != 0)) {
        return -1;
    }

    const size_t smem_bytes = static_cast<size_t>(dim) * sizeof(float);
    if (smem_bytes > 48u * 1024u) {
        if (cudaFuncSetAttribute(
                pruned_head_build_chunk_kernel,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                static_cast<int>(smem_bytes)
            ) != cudaSuccess) {
            cudaGetLastError();
            return -2;
        }
    }

    const auto on = reinterpret_cast<cudaStream_t>(stream);
    pruned_head_build_chunk_kernel<<<num_rows, kThreads, smem_bytes, on>>>(
        residual_raw,
        c_scale,
        slack,
        plane0,
        plane1,
        plane2,
        plane3,
        reinterpret_cast<float4*>(meta1),
        reinterpret_cast<float4*>(meta234),
        row_offset,
        num_rows,
        dim,
        use_rht,
        planes_tiled,
        norm_slack
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -3;
}

AYAKA_API int32_t ayaka_host_register_uva(
    void* host_ptr,
    int64_t nbytes,
    uint64_t* dev_ptr_out,
    int32_t* registered_out
) {
    if (!host_ptr || nbytes <= 0 || !dev_ptr_out || !registered_out) {
        return -1;
    }
    *dev_ptr_out = 0;
    *registered_out = 0;

    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, host_ptr) == cudaSuccess &&
        attr.type == cudaMemoryTypeHost && attr.devicePointer != nullptr) {
        *dev_ptr_out = reinterpret_cast<uint64_t>(attr.devicePointer);
        *registered_out = 0;
        return 0;
    }
    cudaGetLastError();

    cudaError_t err = cudaHostRegister(host_ptr, static_cast<size_t>(nbytes), cudaHostRegisterMapped);
    if (err != cudaSuccess && err != cudaErrorHostMemoryAlreadyRegistered) {
        cudaGetLastError();
        return -2;
    }
    void* dev_ptr = nullptr;
    if (cudaHostGetDevicePointer(&dev_ptr, host_ptr, 0) != cudaSuccess || dev_ptr == nullptr) {
        if (err == cudaSuccess) {
            cudaHostUnregister(host_ptr);
        }
        cudaGetLastError();
        return -3;
    }
    *dev_ptr_out = reinterpret_cast<uint64_t>(dev_ptr);
    *registered_out = (err == cudaSuccess) ? 1 : 0;
    return 0;
}

AYAKA_API int32_t ayaka_host_unregister_uva(void* host_ptr) {
    if (!host_ptr) return 0;
    const cudaError_t err = cudaHostUnregister(host_ptr);
    if (err != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return 0;
}

}  // extern "C"
