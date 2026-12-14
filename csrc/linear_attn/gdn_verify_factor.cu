/*
 * Universal-SM Varlen Gated DeltaNet (GDN) Speculative Verify (Factor-Buffer) & Commit Kernels.
 *
 * Implements zero-mutation speculative verification over fp32 recurrent state S0 [max_slots, HV, K, V]:
 *   - Supports variable-length ragged batches (cu_seqlens) AND arbitrary speculative trees (parent_idx).
 *   - Never mutates live ssm_state during verify; stashes only tiny fp32 factor tuples:
 *       stash_u     [M, HV, V]  (pseudo-value u_i = beta_i * (v_i - exp(g_i) * S_{parent}^T k_i))
 *       stash_k     [M, HV, K]  (normalized/effective key k_i)
 *       stash_g_cum [M, HV]     (cumulative log-decay G_i along root-to-node path)
 *       stash_g     [M, HV]     (step log-decay g_i for bitwise replay oracle)
 *     Memory footprint is ~63.75x smaller than full fp32 state snapshots (2.26 MiB/token across 48 layers).
 *   - ayaka_gdn_commit_factors commits ONLY the accepted path [0..m_r-1] into ssm_state:
 *       mode == 0 (replay):      exact sequential recurrence S = exp(g_t)*S + outer(k_t, u_t)
 *                                -> bitwise parity oracle against non-speculative decode.
 *       mode == 1 (closed_form): single fused pass S = exp(G_m)*S + sum_t exp(G_m - G_t) * outer(k_t, u_t).
 *   - 100% CUDA Graph safe (reads cu_seqlens / state_slots / accepted_counts on device, zero host sync).
 */

#include "ayaka_dtype.cuh"
#include "ayaka_kernels.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

constexpr int kMaxDraftTokens = 64;
constexpr int kThreads = 128;

template <typename T>
__global__ void gdn_verify_factor_kernel(
    const T* __restrict__ q,
    const T* __restrict__ k,
    const T* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ parent_idx,
    float* __restrict__ stash_u,
    float* __restrict__ stash_k,
    float* __restrict__ stash_g_cum,
    float* __restrict__ stash_g,
    T* __restrict__ out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm
) {
    // Grid: (batch * num_v_heads), Block: kThreads (each thread handles a subset of K/V dims)
    const int bid = blockIdx.x;
    const int req_idx = bid / num_v_heads;
    const int hv = bid % num_v_heads;
    if (req_idx >= batch) {
        return;
    }

    const int slot = state_slots[req_idx];
    const int start = cu_seqlens[req_idx];
    const int stop = cu_seqlens[req_idx + 1];
    const int seq_len = stop - start;
    if (seq_len <= 0) {
        return;
    }

    const int tid = threadIdx.x;
    const int hk = hv / (num_v_heads / num_k_heads);

    // Padding slot (slot <= 0): zero output, do not touch state or stash.
    if (slot <= 0) {
        for (int i = 0; i < seq_len; ++i) {
            const int row = start + i;
            for (int vd = tid; vd < v_dim; vd += blockDim.x) {
                out[(static_cast<int64_t>(row) * num_v_heads + hv) * v_dim + vd] =
                    ayaka::from_float<T>(0.0f);
            }
        }
        return;
    }

    // Shared memory layout:
    //   s_vec_k[k_dim]  : current k_i (normalized)
    //   s_vec_q[k_dim]  : current q_i (normalized + scaled)
    //   s_red[kThreads] : reduction scratch
    //   s_g_cum[kMaxDraftTokens] : cumulative log-decay per local node
    //   s_parent[kMaxDraftTokens] : local parent index (-1 for root)
    extern __shared__ float smem[];
    float* s_k = smem;
    float* s_q = s_k + k_dim;
    float* s_red = s_q + k_dim;
    float* s_g_cum = s_red + kThreads;
    int32_t* s_parent = reinterpret_cast<int32_t*>(s_g_cum + kMaxDraftTokens);

    const float* S0 = ssm_state +
        (static_cast<int64_t>(slot) * num_v_heads + hv) * k_dim * v_dim;

    for (int i = 0; i < seq_len; ++i) {
        const int row = start + i;
        const int p_local = (parent_idx != nullptr) ? parent_idx[row] : (i - 1);

        // Load q_i and k_i into shared memory.
        float q_sq = 0.0f;
        float k_sq = 0.0f;
        for (int kd = tid; kd < k_dim; kd += blockDim.x) {
            const int64_t qk_off = (static_cast<int64_t>(row) * num_k_heads + hk) * k_dim + kd;
            const float qv = ayaka::to_float<T>(q[qk_off]);
            const float kv = ayaka::to_float<T>(k[qk_off]);
            s_q[kd] = qv;
            s_k[kd] = kv;
            q_sq += qv * qv;
            k_sq += kv * kv;
        }

        if (use_qk_l2norm) {
            s_red[tid] = q_sq;
            __syncthreads();
            for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            const float q_inv = rsqrtf(s_red[0] + 1e-6f);

            s_red[tid] = k_sq;
            __syncthreads();
            for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
                if (tid < s) s_red[tid] += s_red[tid + s];
                __syncthreads();
            }
            const float k_inv = rsqrtf(s_red[0] + 1e-6f);

            for (int kd = tid; kd < k_dim; kd += blockDim.x) {
                s_q[kd] *= q_inv * scale;
                s_k[kd] *= k_inv;
            }
        } else {
            for (int kd = tid; kd < k_dim; kd += blockDim.x) {
                s_q[kd] *= scale;
            }
        }
        __syncthreads();

        // Stash effective k_i and compute cumulative log-decay G_i.
        const int64_t row_hv = static_cast<int64_t>(row) * num_v_heads + hv;
        for (int kd = tid; kd < k_dim; kd += blockDim.x) {
            stash_k[row_hv * k_dim + kd] = s_k[kd];
        }

        const float g_i = g[row_hv];
        const float beta_i = beta[row_hv];
        const float g_cum_i = (p_local >= 0) ? (s_g_cum[p_local] + g_i) : g_i;
        if (tid == 0) {
            s_g_cum[i] = g_cum_i;
            s_parent[i] = p_local;
            stash_g_cum[row_hv] = g_cum_i;
            stash_g[row_hv] = g_i;
        }
        __syncthreads();

        const float exp_G_i = expf(g_cum_i);

        // Build ancestor chain [p, parent(p), ...] in small local array (max depth <= kMaxDraftTokens).
        int ancestors[kMaxDraftTokens];
        int num_anc = 0;
        int cur = p_local;
        while (cur >= 0 && num_anc < kMaxDraftTokens) {
            ancestors[num_anc++] = cur;
            cur = s_parent[cur];
        }

        // Precompute dot products (k_anc . k_i) and (k_anc . q_i) into shared memory?
        // Each thread owns a slice of vd in [0..v_dim). For k_dim=128, v_dim=128,
        // compute per-vd kv_mem = exp(G_i) * (S0[:, vd] . k_i) + sum_{a in anc} exp(G_i - G_a) * (k_a . k_i) * u_a[vd]
        // and y_i[vd] = exp(G_i) * (S0[:, vd] . q_i) + sum_{a in anc U {i}} exp(G_i - G_a) * (k_a . q_i) * u_a[vd].
        float dot_kk[kMaxDraftTokens];
        float dot_kq[kMaxDraftTokens];
        for (int a = 0; a < num_anc; ++a) {
            const int anc_row = start + ancestors[a];
            const float* k_a = stash_k + (static_cast<int64_t>(anc_row) * num_v_heads + hv) * k_dim;
            float dk = 0.0f;
            float dq = 0.0f;
            for (int kd = 0; kd < k_dim; ++kd) {
                const float ka = k_a[kd];
                dk = fmaf(ka, s_k[kd], dk);
                dq = fmaf(ka, s_q[kd], dq);
            }
            const float decay_factor = expf(g_cum_i - s_g_cum[ancestors[a]]);
            dot_kk[a] = dk * decay_factor;
            dot_kq[a] = dq * decay_factor;
        }
        float dot_ki_qi = 0.0f;
        for (int kd = 0; kd < k_dim; ++kd) {
            dot_ki_qi = fmaf(s_k[kd], s_q[kd], dot_ki_qi);
        }

        for (int vd = tid; vd < v_dim; vd += blockDim.x) {
            // Read S0[:, vd] once for both k_i and q_i!
            float s0_k = 0.0f;
            float s0_q = 0.0f;
            for (int kd = 0; kd < k_dim; ++kd) {
                const float s_val = S0[kd * v_dim + vd];
                s0_k = fmaf(s_val, s_k[kd], s0_k);
                s0_q = fmaf(s_val, s_q[kd], s0_q);
            }

            float kv_mem = exp_G_i * s0_k;
            float y_val = exp_G_i * s0_q;
            for (int a = 0; a < num_anc; ++a) {
                const int anc_row = start + ancestors[a];
                const float u_a =
                    stash_u[(static_cast<int64_t>(anc_row) * num_v_heads + hv) * v_dim + vd];
                kv_mem = fmaf(dot_kk[a], u_a, kv_mem);
                y_val = fmaf(dot_kq[a], u_a, y_val);
            }

            const float v_i = ayaka::to_float<T>(v[row_hv * v_dim + vd]);
            const float u_i = (v_i - kv_mem) * beta_i;
            stash_u[row_hv * v_dim + vd] = u_i;

            y_val = fmaf(dot_ki_qi, u_i, y_val);
            out[row_hv * v_dim + vd] = ayaka::from_float<T>(y_val);
        }
        __syncthreads();
    }
}

__global__ void gdn_commit_factors_kernel(
    float* __restrict__ ssm_state,
    const int32_t* __restrict__ state_slots,
    const int32_t* __restrict__ accepted_counts,
    const int32_t* __restrict__ accepted_rows,
    const float* __restrict__ stash_u,
    const float* __restrict__ stash_k,
    const float* __restrict__ stash_g_cum,
    const float* __restrict__ stash_g,
    int32_t batch,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t max_draft,
    int32_t mode
) {
    // Grid: (batch * num_v_heads), Block: 256 threads iterating over [k_dim * v_dim]
    const int bid = blockIdx.x;
    const int req_idx = bid / num_v_heads;
    const int hv = bid % num_v_heads;
    if (req_idx >= batch) {
        return;
    }

    const int slot = state_slots[req_idx];
    const int m = accepted_counts[req_idx];
    if (slot <= 0 || m <= 0) {
        return;
    }

    float* S = ssm_state + (static_cast<int64_t>(slot) * num_v_heads + hv) * k_dim * v_dim;
    const int32_t* rows = accepted_rows + static_cast<int64_t>(req_idx) * max_draft;
    const int total = k_dim * v_dim;

    if (mode == 0) {
        // Mode 0: Bitwise sequential replay oracle: S = exp(g_t) * S + outer(k_t, u_t)
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int kd = idx / v_dim;
            const int vd = idx % v_dim;
            float s_val = S[idx];
            for (int t = 0; t < m; ++t) {
                const int row = rows[t];
                const int64_t row_hv = static_cast<int64_t>(row) * num_v_heads + hv;
                const float dec = expf(stash_g[row_hv]);
                const float kt = stash_k[row_hv * k_dim + kd];
                const float ut = stash_u[row_hv * v_dim + vd];
                s_val = s_val * dec + kt * ut;
            }
            S[idx] = s_val;
        }
    } else {
        // Mode 1: Single-pass closed-form commit:
        // S = exp(G_last) * S + sum_{t=0..m-1} exp(G_last - G_t) * outer(k_t, u_t)
        const int last_row = rows[m - 1];
        const float G_last = stash_g_cum[static_cast<int64_t>(last_row) * num_v_heads + hv];
        const float exp_G_last = expf(G_last);
        for (int idx = threadIdx.x; idx < total; idx += blockDim.x) {
            const int kd = idx / v_dim;
            const int vd = idx % v_dim;
            float s_val = S[idx] * exp_G_last;
            for (int t = 0; t < m; ++t) {
                const int row = rows[t];
                const int64_t row_hv = static_cast<int64_t>(row) * num_v_heads + hv;
                const float w = expf(G_last - stash_g_cum[row_hv]);
                const float kt = stash_k[row_hv * k_dim + kd];
                const float ut = stash_u[row_hv * v_dim + vd];
                s_val = fmaf(w * kt, ut, s_val);
            }
            S[idx] = s_val;
        }
    }
}

template <typename T>
int32_t launch_gdn_verify(
    const void* q,
    const void* k,
    const void* v,
    const float* g,
    const float* beta,
    const float* ssm_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* parent_idx,
    float* stash_u,
    float* stash_k,
    float* stash_g_cum,
    float* stash_g,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm,
    cudaStream_t stream
) {
    if (batch <= 0 || num_v_heads <= 0) {
        return 0;
    }
    const size_t smem_bytes =
        (2 * k_dim + kThreads + kMaxDraftTokens) * sizeof(float) +
        kMaxDraftTokens * sizeof(int32_t);
    dim3 grid(batch * num_v_heads);
    dim3 block(kThreads);
    gdn_verify_factor_kernel<T><<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const T*>(q),
        reinterpret_cast<const T*>(k),
        reinterpret_cast<const T*>(v),
        g,
        beta,
        ssm_state,
        state_slots,
        cu_seqlens,
        parent_idx,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        reinterpret_cast<T*>(out),
        batch,
        num_k_heads,
        num_v_heads,
        k_dim,
        v_dim,
        scale,
        use_qk_l2norm
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // namespace

extern "C" {

AYAKA_API int32_t ayaka_gdn_verify_factor(
    const void* q,
    const void* k,
    const void* v,
    const float* g,
    const float* beta,
    const float* ssm_state,
    const int32_t* state_slots,
    const int32_t* cu_seqlens,
    const int32_t* parent_idx,
    float* stash_u,
    float* stash_k,
    float* stash_g_cum,
    float* stash_g,
    void* out,
    int32_t batch,
    int32_t num_k_heads,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    float scale,
    int32_t use_qk_l2norm,
    int32_t dtype,
    void* stream
) {
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    switch (dtype) {
        case AYAKA_DTYPE_BF16:
            return launch_gdn_verify<__nv_bfloat16>(
                q, k, v, g, beta, ssm_state, state_slots, cu_seqlens, parent_idx,
                stash_u, stash_k, stash_g_cum, stash_g, out,
                batch, num_k_heads, num_v_heads, k_dim, v_dim, scale, use_qk_l2norm, cu_stream
            );
        case AYAKA_DTYPE_FP16:
            return launch_gdn_verify<__half>(
                q, k, v, g, beta, ssm_state, state_slots, cu_seqlens, parent_idx,
                stash_u, stash_k, stash_g_cum, stash_g, out,
                batch, num_k_heads, num_v_heads, k_dim, v_dim, scale, use_qk_l2norm, cu_stream
            );
        case AYAKA_DTYPE_FP32:
            return launch_gdn_verify<float>(
                q, k, v, g, beta, ssm_state, state_slots, cu_seqlens, parent_idx,
                stash_u, stash_k, stash_g_cum, stash_g, out,
                batch, num_k_heads, num_v_heads, k_dim, v_dim, scale, use_qk_l2norm, cu_stream
            );
        default:
            return -3;
    }
}

AYAKA_API int32_t ayaka_gdn_commit_factors(
    float* ssm_state,
    const int32_t* state_slots,
    const int32_t* accepted_counts,
    const int32_t* accepted_rows,
    const float* stash_u,
    const float* stash_k,
    const float* stash_g_cum,
    const float* stash_g,
    int32_t batch,
    int32_t num_v_heads,
    int32_t k_dim,
    int32_t v_dim,
    int32_t max_draft,
    int32_t mode,
    void* stream
) {
    if (batch <= 0 || num_v_heads <= 0) {
        return 0;
    }
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(batch * num_v_heads);
    dim3 block(256);
    gdn_commit_factors_kernel<<<grid, block, 0, cu_stream>>>(
        ssm_state,
        state_slots,
        accepted_counts,
        accepted_rows,
        stash_u,
        stash_k,
        stash_g_cum,
        stash_g,
        batch,
        num_v_heads,
        k_dim,
        v_dim,
        max_draft,
        mode
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

}  // extern "C"
