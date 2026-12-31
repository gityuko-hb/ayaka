cmake_minimum_required(VERSION 3.24)
project(ayaka_cuda_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "80;86;89;90" CACHE STRING "CUDA SM targets")
endif()

# Keep the standard expf and subnormal handling for inverse-CDF draws. A fast
# exponential can move a prefix across the caller's 24-bit uniform.
add_library(ayaka_sampling OBJECT ops/fused_sampling.cu)
target_include_directories(ayaka_sampling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(ayaka_sampling PRIVATE AYAKA_BUILD_SHARED=1)
target_compile_options(ayaka_sampling PRIVATE -O3)
set_target_properties(ayaka_sampling PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_library(ayaka_cuda_kernels SHARED
    kvcache/wht_int4_kernel.cu
    kvcache/fp8_codec_kernel.cu
    kvcache/reshape_and_cache_kernel.cu
    kvcache/sphere_index_kernel.cu
    kvcache/sealkv_kernel.cu
    kvcache/sealkv_fused_smem_attn.cu
    kvcache/sealkv_tiered_index_kernel.cu
    kvcache/flashcore_ops.cu
    attention/paged_decode_splitkv.cu
    attention/paged_ragged_attention.cu
    attention/sealkv_paged_decode.cu
    attention/sealkv_paged_ragged.cu
    attention/sealkv_tiered_decode.cu
    attention/relative_attention.cu
    attention/build_metadata.cu
    gemm/lut3_gemm.cu
    gemm/lut2_4d_gemm.cu
    gemm/mxfp4_gemm.cu
    gemm/mxfp8_gemm.cu
    gemm/nvfp4_gemm.cu
    gemm/fp8_block_gemv.cu
    gemm/float_gemv.cu
    gemm/int4_gemv.cu
    ops/fused_qkv_rope_store.cu
    ops/fused_norm_act.cu
    ops/host_mailbox.cu
    ops/pruned_head.cu
    $<TARGET_OBJECTS:ayaka_sampling>
    ops/paged_pool_host.cc
    ops/paged_replay.cc
    linear_attn/gdn_conv_verify.cu
    linear_attn/gdn_decode_fused.cu
    linear_attn/gdn_verify_factor.cu
    distributed/custom_allreduce.cu
    cache/pure_cache.cu
    io/direct_io.cc
    io/arena_io.cc
    io/io_daemon.cc
    io/doorbell.cu
    io/hugepage_ring.cu
    cpu/numa_affinity.cc
    cpu/fp8_rows_avx2.cc
    cpu/fp8_rows_avx512.cc
    cpu/host_rows_float_avx2.cc
    cpu/host_rows_float_avx512.cc
    cpu/host_rows_int4_avx2.cc
    cpu/host_rows_int4_avx512.cc
    cpu/host_rows_fp4_avx2.cc
    cpu/host_rows_fp4_avx512.cc
    cpu/host_experts.cc
    cpu/simd_gemm.cc
    cpu/simd_gemm_avx2.cc
    cpu/simd_gemm_avx512.cc
)

if(MSVC)
    # Static cudart requests LIBCMT. Keep one CRT in the DLL. Its C ABI only
    # lends buffers and returns opaque handles freed by the same DLL.
    if(NOT DEFINED CMAKE_MSVC_RUNTIME_LIBRARY AND
       (NOT DEFINED CMAKE_CUDA_RUNTIME_LIBRARY OR CMAKE_CUDA_RUNTIME_LIBRARY STREQUAL "Static"))
        set_property(TARGET ayaka_cuda_kernels ayaka_sampling PROPERTY
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
    set_source_files_properties(
        cpu/simd_gemm_avx2.cc
        cpu/fp8_rows_avx2.cc
        cpu/host_rows_float_avx2.cc
        cpu/host_rows_int4_avx2.cc
        cpu/host_rows_fp4_avx2.cc
        PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(
        cpu/simd_gemm_avx512.cc
        cpu/fp8_rows_avx512.cc
        cpu/host_rows_float_avx512.cc
        cpu/host_rows_int4_avx512.cc
        cpu/host_rows_fp4_avx512.cc
        PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|i[3-6]86")
    set_source_files_properties(cpu/simd_gemm_avx2.cc PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
    set_source_files_properties(
        cpu/simd_gemm_avx512.cc
        cpu/host_rows_float_avx512.cc
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mfma")
    set_source_files_properties(
        cpu/fp8_rows_avx2.cc
        cpu/host_rows_float_avx2.cc
        cpu/host_rows_int4_avx2.cc
        cpu/host_rows_fp4_avx2.cc
        PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
    set_source_files_properties(
        cpu/fp8_rows_avx512.cc
        cpu/host_rows_int4_avx512.cc
        cpu/host_rows_fp4_avx512.cc
        PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mfma")
endif()

target_include_directories(ayaka_cuda_kernels PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_compile_definitions(ayaka_cuda_kernels PRIVATE AYAKA_BUILD_SHARED=1)

set_target_properties(ayaka_cuda_kernels PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)

target_compile_options(ayaka_cuda_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-O3>
)
# Preserve subnormal weights and results in dense FP32 and UE8M0=0 MX projections.
set_source_files_properties(
    gemm/mxfp4_gemm.cu gemm/mxfp8_gemm.cu gemm/float_gemv.cu
    PROPERTIES COMPILE_OPTIONS "--ftz=false"
)
# SealKV Tiered index builder computes certified conservative upper bounds (round-up FP16/UINT4)
# and requires IEEE-accurate sqrt/div/subnormals rather than --use_fast_math approximations.
set_source_files_properties(
    kvcache/sealkv_tiered_index_kernel.cu
    PROPERTIES COMPILE_OPTIONS "--ftz=false;--prec-sqrt=true;--prec-div=true"
)

if(MSVC)
    target_compile_options(ayaka_cuda_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>
    )
endif()
