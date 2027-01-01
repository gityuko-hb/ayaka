#pragma once
/*
 * What the compiled GPU generation offers, and the inline PTX the kernels share.
 *
 * Every generation is compiled on its own, so a kernel chooses its path with these macros and never with a
 * runtime check. __CUDA_ARCH__ is not defined while the host half of a file is compiled: test the macros with
 * #if, not #ifdef. The suffix `a` in an architecture list (90a) selects instructions that only run on exactly
 * that generation; __CUDA_ARCH__ is the same with and without it.
 */

#include <atomic>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
#define AYAKA_HAS_SM80 1  // cp.async, and mma.m16n8k16 on BF16 and FP16
#else
#define AYAKA_HAS_SM80 0
#endif
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
#define AYAKA_HAS_SM89 1  // mma.m16n8k32 on FP8, and conversions to and from FP8
#else
#define AYAKA_HAS_SM89 0
#endif
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define AYAKA_HAS_SM90A 1  // wgmma. Only code for 90a has it, not code for 90 or for a newer generation
#else
#define AYAKA_HAS_SM90A 0
#endif

namespace ayaka {

// Cached SM count of the current CUDA device (queried once per device, zero hot-path overhead).
inline int cached_sm_count() {
    static std::atomic<int> sms[64];
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess || device < 0 || device >= 64) {
        return 16;
    }
    int count = sms[device].load(std::memory_order_relaxed);
    if (count == 0) {
        int queried = 16;
        if (cudaDeviceGetAttribute(&queried, cudaDevAttrMultiProcessorCount, device) == cudaSuccess &&
            queried > 0) {
            count = queried;
        } else {
            count = 16;
        }
        sms[device].store(count, std::memory_order_relaxed);
    }
    return count;
}

}  // namespace ayaka

namespace ayaka::ptx {

// d += a @ b for one 16 x 8 tile and 16 columns of K. T is __nv_bfloat16 or __half.
template <typename T>
__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

#if AYAKA_HAS_SM80
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Asynchronous global to shared copies. `cg` skips L1 and takes 16 bytes only; `ca` goes through L1.
// With `valid` false nothing is read and the shared bytes become zero; the address must still be readable.
__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 16 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_ca_4(void* smem_ptr, const void* gmem_ptr, bool valid) {
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_bytes = valid ? 4 : 0;
    asm volatile(
        "cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
        :
        : "r"(dst), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

// Reads past L1, which does not see what other SMs wrote during this launch.
__device__ __forceinline__ float4 ld_global_cg(const float4* src) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(src));
    return v;
}

__device__ __forceinline__ float ld_global_cg_f32(const float* src) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(src));
    return v;
}

__device__ __forceinline__ int32_t atomic_add_acquire(int32_t* addr, int32_t val) {
    int32_t old;
    asm volatile("atom.global.acquire.gpu.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(addr), "r"(val) : "memory");
    return old;
}

// Four 8 x 8 matrices of 16-bit values. Every lane names one row of 16 bytes: lanes 0-7 those of the first
// matrix, 8-15 of the second, and so on. r[i] gets two neighbours of matrix i, in the layout of an MMA fragment.
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_row) {
    const uint32_t src = static_cast<uint32_t>(__cvta_generic_to_shared(smem_row));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(src)
    );
}

// The same matrices, transposed: r[i] gets two neighbours of a column of matrix i.
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_row) {
    const uint32_t src = static_cast<uint32_t>(__cvta_generic_to_shared(smem_row));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(src)
    );
}

// d += a @ b for one 16 x 8 tile and 32 columns of K, both E4M3: four neighbours of K fill a register.
__device__ __forceinline__ void mma_m16n8k32_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if AYAKA_HAS_SM89
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
#endif
}

// d += a @ b for one 16 x 8 tile and 32 columns of K, both signed int8 (SM 80 through SM 120 Blackwell).
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// d += popc(a ^ b) for one 16 x 8 tile and 256 columns of K, 1-bit XOR+POPC (SM 80 through SM 90).
__device__ __forceinline__ void mma_m16n8k256_b1_xor(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 1000)
    asm volatile(
        "mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#endif
}

// Streaming 128-bit global load with L1::evict_first hint (keeps KV cache and activations warm in L2).
__device__ __forceinline__ uint4 ld_global_evict_first_u4(const uint4* src) {
    uint4 v;
    asm volatile(
        "ld.global.L1::evict_first.v4.u32 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(src)
    );
    return v;
}

// Waits until at most N_WAIT of the groups this thread committed last are still under way.
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#else
template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(
    float&, float&, float&, float&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
__device__ __forceinline__ void mma_m16n8k32_s8(
    int32_t&, int32_t&, int32_t&, int32_t&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
__device__ __forceinline__ void mma_m16n8k256_b1_xor(
    int32_t&, int32_t&, int32_t&, int32_t&, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t
) {}
__device__ __forceinline__ uint4 ld_global_evict_first_u4(const uint4* src) { return *src; }
__device__ __forceinline__ void cp_async_cg_16(void*, const void*, bool) {}
__device__ __forceinline__ void cp_async_ca_16(void*, const void*, bool) {}
__device__ __forceinline__ void cp_async_ca_4(void*, const void*, bool) {}
__device__ __forceinline__ void cp_async_commit() {}
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&)[4], const void*) {}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&)[4], const void*) {}
__device__ __forceinline__ float4 ld_global_cg(const float4* src) { return *src; }
__device__ __forceinline__ float ld_global_cg_f32(const float* src) { return *src; }
__device__ __forceinline__ int32_t atomic_add_acquire(int32_t* addr, int32_t val) {
    int32_t old = *addr;
    *addr = old + val;
    return old;
}
template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {}
#endif

#if AYAKA_HAS_SM90A
// Products of a warpgroup, 4 warps that own 64 rows together. a and d are laid out as for mma_m16n8k16, 8 columns of d
// after each other. b describes a matrix in shared memory, see wgmma_matrix. They run on their own: wgmma_begin comes
// before them, and nothing may touch d or the matrix until wgmma_end has returned.
//
// d += a @ b with 16 columns. b holds a column in a line: 16 of its neighbours along K, from its address on.
template <typename T>
__device__ void wgmma_m64n16k16(float (&d)[2][4], const uint32_t (&a)[4], uint64_t b);
template <>
__device__ __forceinline__ void wgmma_m64n16k16<__nv_bfloat16>(float (&d)[2][4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile(
        "{\n"
        ".reg .pred add;\n"
        "setp.eq.b32 add, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7"
        "}, {%8, %9, %10, %11}, %12, add, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
    );
}
template <>
__device__ __forceinline__ void wgmma_m64n16k16<__half>(float (&d)[2][4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile(
        "{\n"
        ".reg .pred add;\n"
        "setp.eq.b32 add, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n16k16.f32.f16.f16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7"
        "}, {%8, %9, %10, %11}, %12, add, 1, 1, 0;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
    );
}
// d += a @ b with 64 columns. b holds the 64 values of a line of K next to each other.
template <typename T>
__device__ void wgmma_m64n64k16(float (&d)[8][4], const uint32_t (&a)[4], uint64_t b);
template <>
__device__ __forceinline__ void wgmma_m64n64k16<__nv_bfloat16>(float (&d)[8][4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile(
        "{\n"
        ".reg .pred add;\n"
        "setp.eq.b32 add, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, add, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
    );
}
template <>
__device__ __forceinline__ void wgmma_m64n64k16<__half>(float (&d)[8][4], const uint32_t (&a)[4], uint64_t b) {
    asm volatile(
        "{\n"
        ".reg .pred add;\n"
        "setp.eq.b32 add, 0, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {"
            "%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
            "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31"
        "}, {%32, %33, %34, %35}, %36, add, 1, 1, 1;\n"
        "}\n"
        : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]),
          "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]), "+f"(d[1][3]),
          "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]),
          "+f"(d[3][0]), "+f"(d[3][1]), "+f"(d[3][2]), "+f"(d[3][3]),
          "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]),
          "+f"(d[5][0]), "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]),
          "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),
          "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b)
    );
}
__device__ __forceinline__ void wgmma_begin() {
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_end() {
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n" ::: "memory");
}

// A matrix in lines of 128 bytes, with the 16-byte words of line n at places word ^ (n % 8): 128-byte swizzling. The
// lines start at a multiple of 1024 bytes and follow each other.
__device__ __forceinline__ uint64_t wgmma_matrix(const void* smem_ptr) {
    const uint64_t address = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr)) & 0x3FFFFu;
    constexpr uint64_t kEightLines = 1024 >> 4;
    constexpr uint64_t kSwizzle128 = 1;
    return address >> 4 | uint64_t{1} << 16 | kEightLines << 32 | kSwizzle128 << 62;
}
#endif

}  // namespace ayaka::ptx
