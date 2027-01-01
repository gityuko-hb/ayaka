# 3.25 is the first version that accepts architectures such as 90a.
cmake_minimum_required(VERSION 3.25)

# project() fills CMAKE_CUDA_ARCHITECTURES with the one architecture nvcc builds for on its own, so whether the
# caller chose any has to be asked before it.
set(AYAKA_CHOOSE_ARCHITECTURES OFF)
if(NOT CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(AYAKA_CHOOSE_ARCHITECTURES ON)
endif()

project(ayaka_cuda_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(AYAKA_CHOOSE_ARCHITECTURES)
    # Code for 90a, 100a and 120a runs on exactly that generation. Newer ones (SM 10.3, 12.1) compile the PTX of
    # SM 8.9 when the library is loaded, so keep at least one architecture without a suffix in this list.
    set(AYAKA_ARCHITECTURES "80;86;89;90a")
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL 12.8)
        list(APPEND AYAKA_ARCHITECTURES 100a 120a)
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${AYAKA_ARCHITECTURES}" CACHE STRING "CUDA SM targets" FORCE)
endif()
set(AYAKA_NVCC_THREADS 4 CACHE STRING "Architectures nvcc compiles at the same time for one file")

# Keep the standard expf and subnormal handling for inverse-CDF draws. A fast
# exponential can move a prefix across the caller's 24-bit uniform.
add_library(ayaka_sampling OBJECT ops/fused_sampling.cu)
target_include_directories(ayaka_sampling PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(ayaka_sampling PRIVATE AYAKA_BUILD_SHARED=1)
target_compile_options(ayaka_sampling PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--threads=${AYAKA_NVCC_THREADS}>
)
set_target_properties(ayaka_sampling PROPERTIES POSITION_INDEPENDENT_CODE ON)

# These kernels must agree with torch in FP32. --use_fast_math turns tanhf into an instruction with a relative
# error of 2^-11 and cannot be switched off again for one file of a target, so they are a target of their own.
add_library(ayaka_inkling_layer OBJECT ops/inkling_layer.cu)
target_include_directories(ayaka_inkling_layer PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
)
target_compile_definitions(ayaka_inkling_layer PRIVATE AYAKA_BUILD_SHARED=1)
set_target_properties(ayaka_inkling_layer PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
    POSITION_INDEPENDENT_CODE ON
)
target_compile_options(ayaka_inkling_layer PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3;--threads=${AYAKA_NVCC_THREADS}>
)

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
    attention/paged_decode_segments.cu
    attention/paged_decode_shared.cu
    attention/paged_ragged_attention.cu
    attention/sealkv_paged_decode.cu
    attention/sealkv_paged_ragged.cu
    attention/sealkv_tiered_decode.cu
    attention/relative_attention.cu
    attention/mla_paged.cu
    attention/build_metadata.cu
    gemm/lut3_gemm.cu
    gemm/lut2_4d_gemm.cu
    gemm/mxfp4_gemm.cu
    gemm/mxfp8_gemm.cu
    gemm/nvfp4_gemm.cu
    gemm/fp8_block_gemv.cu
    gemm/fp8_block_gemm.cu
    gemm/float_gemv.cu
    gemm/int4_gemv.cu
    gemm/int4_gemm.cu
    ops/fused_qkv_rope_store.cu
    ops/fused_norm_act.cu
    ops/host_mailbox.cu
    ops/pruned_head.cu
    ops/pruned_head_batched.cu
    ops/pruned_head_build.cu
    ops/vocab_tiled_head.cu
    $<TARGET_OBJECTS:ayaka_sampling>
    $<TARGET_OBJECTS:ayaka_inkling_layer>
    ops/paged_pool_host.cc
    ops/paged_replay.cc
    linear_attn/gdn_conv_verify.cu
    linear_attn/gdn_decode_fused.cu
    linear_attn/gdn_prefill.cu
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
        set_property(TARGET ayaka_cuda_kernels ayaka_sampling ayaka_inkling_layer PROPERTY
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
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math;-O3;--threads=${AYAKA_NVCC_THREADS}>
)
# MXFP4/MXFP8 with UE8M0=0, dense FP32 projections, and FP32 Stage-5 reductions preserve subnormals.
set_source_files_properties(
    gemm/mxfp4_gemm.cu gemm/mxfp8_gemm.cu gemm/float_gemv.cu ops/pruned_head.cu ops/pruned_head_batched.cu ops/vocab_tiled_head.cu
    PROPERTIES COMPILE_OPTIONS "--ftz=false"
)
# SealKV Tiered index builder computes certified conservative upper bounds (round-up FP16/UINT4)
# and requires IEEE-accurate sqrt/div/subnormals rather than --use_fast_math approximations.
set_source_files_properties(
    kvcache/sealkv_tiered_index_kernel.cu ops/pruned_head_build.cu
    PROPERTIES COMPILE_OPTIONS "--ftz=false;--prec-sqrt=true;--prec-div=true"
)

if(MSVC)
    target_compile_options(ayaka_cuda_kernels PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/O2>
    )
endif()
