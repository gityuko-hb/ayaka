/*
 * INT4 W4A16 product on Tensor Cores, for the layouts of ayaka_int4_gemv: packed_k and marlin / gptq, with or
 * without zero points. The tile loop is tile_gemm.cuh; this file only decodes the weights.
 */

#include "ayaka_kernels.h"
#include "packed_gemm.cuh"
#include "tile_gemm.cuh"

namespace {

using namespace ayaka::packed;

// 2^e with room for a nibble in the lowest bits of the mantissa: a nibble or-ed into it adds its value.
template <typename T>
struct NibbleBase;
template <>
struct NibbleBase<__nv_bfloat16> {
    static constexpr uint32_t kPair = 0x43004300u;  // 128
    static constexpr float kValue = 128.0f;
};
template <>
struct NibbleBase<__half> {
    static constexpr uint32_t kPair = 0x64006400u;  // 1024
    static constexpr float kValue = 1024.0f;
};

__device__ __forceinline__ uint32_t subtract_pair(uint32_t pair, __nv_bfloat16 v) {
#if AYAKA_HAS_SM80
    const __nv_bfloat162 d = __hsub2(*reinterpret_cast<const __nv_bfloat162*>(&pair), __bfloat162bfloat162(v));
    return *reinterpret_cast<const uint32_t*>(&d);
#else
    return pair;
#endif
}

__device__ __forceinline__ uint32_t subtract_pair(uint32_t pair, __half v) {
    const __half2 d = __hsub2(*reinterpret_cast<const __half2*>(&pair), __half2half2(v));
    return *reinterpret_cast<const uint32_t*>(&d);
}

// (q - zero) * scale for the two weights of a byte. Only the product rounds.
template <typename T>
__device__ __forceinline__ uint32_t decode_pair(uint32_t byte_val, T zero_plus_base, T scale) {
    const uint32_t pair = ((byte_val | (byte_val << 12)) & 0x000F000Fu) | NibbleBase<T>::kPair;
    return scale_pair<T>(subtract_pair(pair, zero_plus_base), scale);
}

enum ZeroPoints { kSymmetric, kBytes, kNibbles };

template <typename T, WeightLayout LAYOUT, ZeroPoints ZP>
struct Int4Weights {
    struct Scales {
        T scale[4];           // of 32 weights each
        T zero_plus_base[4];
    };
    static constexpr int kTableWords = 0;
    static constexpr WeightLayout kLayout = LAYOUT;
    static constexpr bool kSlowDecode = false;
    static constexpr bool kStageScale = false;
    static constexpr bool kAligned = true;

    const uint32_t* words;  // [n, k / 8], or [k / 8, n] for kColumns
    const T* scale_values;  // [n, groups], or [groups, n]
    const void* zeros;      // bytes as the scales; nibbles in words of 8 along the last dimension
    int n;
    int k;
    int groups;
    BlockGroups index;
    int zp_offset;

    template <typename U>
    __device__ __forceinline__ int lookup(uint32_t*, int, int) const { return 0; }
    __device__ __forceinline__ const uint8_t* row(int64_t row, int k0) const {
        const int64_t at = LAYOUT == kRows ? row * (k >> 3) + (k0 >> 3) : static_cast<int64_t>(k0 >> 3) * n + row;
        return reinterpret_cast<const uint8_t*>(words + at);
    }
    static constexpr __host__ __device__ int bytes(int count) { return count >> 1; }

    __device__ __forceinline__ float zero(int64_t row, int group) const {
        if constexpr (ZP == kSymmetric) {
            return 8.0f;
        } else if constexpr (ZP == kBytes) {
            return static_cast<float>(static_cast<const uint8_t*>(zeros)[row * groups + group] + zp_offset);
        } else {
            const int64_t at = LAYOUT == kRows ? row * (groups >> 3) + (group >> 3)
                                               : static_cast<int64_t>(group) * (n >> 3) + (row >> 3);
            const int bit = 4 * (static_cast<int>(LAYOUT == kRows ? group : row) & 7);
            const uint32_t word = static_cast<const uint32_t*>(zeros)[at];
            return static_cast<float>(static_cast<int>((word >> bit) & 0xFu) + zp_offset);
        }
    }

    template <int STAGE_K>
    __device__ __forceinline__ int64_t stride() const {
        return LAYOUT == kRows ? bytes(STAGE_K) : static_cast<int64_t>(STAGE_K / 8) * n * 4;
    }

    template <int STAGE_K>
    __device__ __forceinline__ Scales scales(int64_t row, int k0, int count) const {
        const int first = index.of(k0 >> 5);
        Scales s;
        read_scale(row, first, s.scale[0], s.zero_plus_base[0]);
        #pragma unroll
        for (int i = 1; i < STAGE_K / 32; ++i) {
            const int group = i * 32 < count ? index.of((k0 >> 5) + i) : first;
            s.scale[i] = s.scale[0];
            s.zero_plus_base[i] = s.zero_plus_base[0];
            if (group != first) {
                read_scale(row, group, s.scale[i], s.zero_plus_base[i]);
            }
        }
        return s;
    }

    __device__ __forceinline__ void read_scale(int64_t row, int group, T& scale, T& zero_plus_base) const {
        scale = scale_values[LAYOUT == kRows ? row * groups + group : static_cast<int64_t>(group) * n + row];
        zero_plus_base = ayaka::from_float<T>(NibbleBase<T>::kValue + zero(row, group));
    }

    template <typename U, int PITCH>
    __device__ __forceinline__ void decode(
        const uint8_t* raw, int, const Scales& s, int step, int c, uint32_t& b0, uint32_t& b1
    ) const {
        constexpr int kNextWord = LAYOUT == kRows ? 4 : PITCH;
        const uint32_t w0 = *reinterpret_cast<const uint32_t*>(raw + 2 * step * kNextWord);
        const uint32_t w1 = *reinterpret_cast<const uint32_t*>(raw + (2 * step + 1) * kNextWord);
        b0 = decode_pair<T>((w0 >> (8 * c)) & 0xFFu, s.zero_plus_base[step >> 1], s.scale[step >> 1]);
        b1 = decode_pair<T>((w1 >> (8 * c)) & 0xFFu, s.zero_plus_base[step >> 1], s.scale[step >> 1]);
    }
};

template <typename T, WeightLayout LAYOUT, ZeroPoints ZP>
void launch(
    const T* x,
    const Int4Weights<T, LAYOUT, ZP>& weights,
    const T* bias,
    T* out,
    int m,
    cudaStream_t stream,
    const SplitWorkspace& workspace
) {
    launch_tiles(x, weights, bias, out, m, weights.n, weights.k, stream, workspace);
}

template <typename T>
int32_t launch_layout(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t packing,
    int32_t zp_offset,
    cudaStream_t stream,
    const SplitWorkspace& workspace
) {
    const auto* xp = static_cast<const T*>(x);
    const auto* w = reinterpret_cast<const uint32_t*>(qweight);
    const auto* s = static_cast<const T*>(scales);
    const auto* b = static_cast<const T*>(bias);
    auto* o = static_cast<T*>(out);
    const int groups = k / group_size;
    const BlockGroups index(group_size);
    if (packing == AYAKA_INT4_MARLIN_I32ZP) {
        if (qzeros == nullptr) {
            launch<T, kColumns, kSymmetric>(xp, {w, s, nullptr, n, k, groups, index, 0}, b, o, m, stream, workspace);
        } else {
            launch<T, kColumns, kNibbles>(xp, {w, s, qzeros, n, k, groups, index, zp_offset}, b, o, m, stream, workspace);
        }
    } else if (qzeros == nullptr) {
        launch<T, kRows, kSymmetric>(xp, {w, s, nullptr, n, k, groups, index, 0}, b, o, m, stream, workspace);
    } else if (packing == AYAKA_INT4_PACKED_K_U8ZP) {
        launch<T, kRows, kBytes>(xp, {w, s, qzeros, n, k, groups, index, zp_offset}, b, o, m, stream, workspace);
    } else {
        launch<T, kRows, kNibbles>(xp, {w, s, qzeros, n, k, groups, index, zp_offset}, b, o, m, stream, workspace);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -3;
}

}  // namespace

extern "C" AYAKA_API int64_t ayaka_split_workspace_bytes(
    int32_t m, int32_t n, int32_t k, int64_t* counter_bytes
) {
    const GpuShape gpu = gpu_shape();
    if (!may_split(gpu, m, n, k)) {
        return 0;
    }
    if (counter_bytes != nullptr) {
        *counter_bytes = split_counter_bytes(gpu);
    }
    return split_workspace_bytes(gpu);
}

extern "C" AYAKA_API int32_t ayaka_int4_gemm_ex(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* workspace,
    int64_t workspace_bytes,
    void* stream
) {
    if (!x || !qweight || !scales || !out || m_dim <= 0 || n_dim <= 0 || k_dim <= 0 || group_size <= 0 ||
        (group_size & 31) != 0 || (k_dim % group_size) != 0 ||
        ((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(qweight)) & 15) != 0) {
        return -1;
    }
    const void* zeros = symmetric ? nullptr : qzeros;
    switch (packing) {
        case AYAKA_INT4_MARLIN_I32ZP:
            // Four neighbouring rows are copied together, eight share a word of zero points.
            if ((n_dim & (zeros != nullptr ? 7 : 3)) != 0) {
                return -1;
            }
            break;
        case AYAKA_INT4_PACKED_K_I32ZP:
            if (zeros != nullptr && ((k_dim / group_size) & 7) != 0) {
                return -1;
            }
            break;
        case AYAKA_INT4_PACKED_K_U8ZP:
            break;
        default:
            return -1;
    }
    auto st = reinterpret_cast<cudaStream_t>(stream);
    const SplitWorkspace split{workspace, workspace_bytes};
    if (dtype_code == AYAKA_DTYPE_BF16) {
        return launch_layout<__nv_bfloat16>(
            x, qweight, scales, zeros, bias, out, m_dim, n_dim, k_dim, group_size, packing, zp_offset, st, split
        );
    }
    if (dtype_code == AYAKA_DTYPE_FP16) {
        return launch_layout<__half>(
            x, qweight, scales, zeros, bias, out, m_dim, n_dim, k_dim, group_size, packing, zp_offset, st, split
        );
    }
    return -2;
}

extern "C" AYAKA_API int32_t ayaka_int4_gemm(
    const void* x,
    const int32_t* qweight,
    const void* scales,
    const void* qzeros,
    const void* bias,
    void* out,
    int32_t m_dim,
    int32_t n_dim,
    int32_t k_dim,
    int32_t group_size,
    int32_t packing,
    int32_t symmetric,
    int32_t zp_offset,
    int32_t dtype_code,
    void* stream
) {
    return ayaka_int4_gemm_ex(
        x, qweight, scales, qzeros, bias, out, m_dim, n_dim, k_dim, group_size, packing, symmetric, zp_offset, dtype_code,
        nullptr, 0, stream
    );
}
