# SPDX-License-Identifier: Apache-2.0
# r80 — Pure C++20 / CUDA 12.9 SM80 Ampere Build (Zero Torch, Zero Python).
cmake_minimum_required(VERSION 3.20)

# Lock Ampere SM80 AOT target before project() initializes CUDA language flags.
set(CMAKE_CUDA_ARCHITECTURES 80 CACHE STRING "Target CUDA architectures (SM80 Ampere)" FORCE)

project(r80_sm80 VERSION 2.0.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# CMake < 3.25.2 does not populate CUDA20 dialect flags for NVCC >= 12.0.
if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA"
   AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.0"
   AND (NOT DEFINED CMAKE_CUDA20_STANDARD_COMPILE_OPTION
        OR CMAKE_CUDA20_STANDARD_COMPILE_OPTION STREQUAL ""))
  set(CMAKE_CUDA20_STANDARD_COMPILE_OPTION "-std=c++20")
  set(CMAKE_CUDA20_EXTENSION_COMPILE_OPTION "-std=c++20")
endif()

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

# L0 Runtime sources
set(ONECAT_RUNTIME_SRCS
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/error.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abi_layout.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/device_session.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/sm_partition.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/vram_pool.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/mapped_range.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/pinned_ring.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/graph_cache.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/abort_coordinator.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/runtime/cuda_trace.cpp"
)

# L1 Communicator sources
file(GLOB ONECAT_COMM_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/comm/*.cpp"
)

# L2 Capability-family AOT SM80 kernel sources
file(GLOB_RECURSE ONECAT_KERNEL_SRCS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/*.cu"
)

add_library(r80_sm80 SHARED
  ${ONECAT_RUNTIME_SRCS}
  ${ONECAT_COMM_SRCS}
  ${ONECAT_KERNEL_SRCS}
)

set_target_properties(r80_sm80 PROPERTIES
  OUTPUT_NAME "r80_sm80"
  CUDA_ARCHITECTURES "80"
  CUDA_SEPARABLE_COMPILATION OFF
  POSITION_INDEPENDENT_CODE ON
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

target_include_directories(r80_sm80
  PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
  PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

# Strict numerical accuracy: NEVER enable --use_fast_math globally.
target_compile_options(r80_sm80 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -fPIC -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
)

# HARD INVARIANT: Link ONLY CUDA runtime, cuBLAS, cuBLASLt, rt, pthread, dl.
# Zero libtorch, zero ATen, zero c10, zero libpython, zero compile-time libnccl.
target_link_libraries(r80_sm80 PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  rt
  pthread
  dl
)

# ---- CTest Unit, Precision & Roofline Suite ----
enable_testing()

function(onecat_add_test_if_exists target_name base_relpath)
  set(_src "")
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cpp")
  elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
    set(_src "${CMAKE_CURRENT_SOURCE_DIR}/${base_relpath}.cu")
  endif()
  if(_src)
    add_executable(${target_name} "${_src}")
    target_include_directories(${target_name} PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/include"
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_compile_options(${target_name} PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra -Wno-unused-parameter>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Wno-deprecated-gpu-targets -Xcompiler=-fPIC --expt-relaxed-constexpr>
    )
    set_target_properties(${target_name} PROPERTIES
      CUDA_ARCHITECTURES "80"
      BUILD_RPATH "\$ORIGIN"
    )
    target_link_libraries(${target_name} PRIVATE
      r80_sm80
      CUDA::cudart
      pthread
      m
    )
    add_test(NAME ${target_name} COMMAND ${target_name})
  endif()
endfunction()

onecat_add_test_if_exists(test_abi_layout "tests/test_abi_layout")
onecat_add_test_if_exists(test_sm80_mma_compat "tests/test_sm80_mma_compat")
onecat_add_test_if_exists(test_runtime_comm "tests/test_runtime_comm")
onecat_add_test_if_exists(test_gemm_moe_norm "tests/test_gemm_moe_norm")
onecat_add_test_if_exists(test_attn_ssm_spec "tests/test_attn_ssm_spec")
onecat_add_test_if_exists(test_qwen4_v41_inkling "tests/test_qwen4_v41_inkling")
onecat_add_test_if_exists(test_vision "tests/test_vision")
onecat_add_test_if_exists(test_wna16 "tests/test_wna16")
onecat_add_test_if_exists(test_gguf "tests/test_gguf")
onecat_add_test_if_exists(test_prefix_numerics "tests/test_prefix_numerics")
onecat_add_test_if_exists(test_gdp_kernel "tests/test_gdp_kernel")
onecat_add_test_if_exists(test_wide_res_router "tests/test_wide_res_router")
onecat_add_test_if_exists(test_dsa_indexer_prep "tests/test_dsa_indexer_prep")
onecat_add_test_if_exists(test_mla_sparse "tests/test_mla_sparse")
onecat_add_test_if_exists(test_row_tiers "tests/test_row_tiers")
onecat_add_test_if_exists(test_spec_ring_layout "tests/test_spec_ring_layout")
onecat_add_test_if_exists(test_moe_mxfp4_decode_det "tests/test_moe_mxfp4_decode_det")
onecat_add_test_if_exists(test_gumbel_argmax "tests/test_gumbel_argmax")
onecat_add_test_if_exists(test_gumbel_nucleus "tests/test_gumbel_nucleus")
onecat_add_test_if_exists(test_draft_certainty "tests/test_draft_certainty")
onecat_add_test_if_exists(test_mhc_beside "tests/test_mhc_beside")
onecat_add_test_if_exists(test_moe_fitq_decode "tests/test_moe_fitq_decode")
onecat_add_test_if_exists(test_moe_fitq_reference "tests/test_moe_fitq_reference")
onecat_add_test_if_exists(test_moe_fitq_rows "tests/test_moe_fitq_rows")
onecat_add_test_if_exists(test_engram_gate "tests/test_engram_gate")
onecat_add_test_if_exists(test_sm8_multi "tests/test_sm8_multi")
onecat_add_test_if_exists(test_fp8_tiles "tests/test_fp8_tiles")
onecat_add_test_if_exists(test_fp8_tiles_int8 "tests/test_fp8_tiles_int8")
onecat_add_test_if_exists(test_index_score_h8 "tests/test_index_score_h8")
onecat_add_test_if_exists(test_index_score_q8 "tests/test_index_score_q8")
onecat_add_test_if_exists(test_token_sparse_h32 "tests/test_token_sparse_h32")
onecat_add_test_if_exists(test_lm_head_sm8_topk "tests/test_lm_head_sm8_topk")
onecat_add_test_if_exists(test_spec_sample "tests/test_spec_sample")
onecat_add_test_if_exists(test_draft_pick_tp2 "tests/test_draft_pick_tp2")
onecat_add_test_if_exists(test_moe_fitq_relu2 "tests/test_moe_fitq_relu2")
onecat_add_test_if_exists(test_comm_route_lane "tests/test_comm_route_lane")
onecat_add_test_if_exists(test_ce_exchange "tests/test_ce_exchange")
onecat_add_test_if_exists(test_sum8_norm "tests/test_sum8_norm")
onecat_add_test_if_exists(test_sum8_plain "tests/test_sum8_plain")
onecat_add_test_if_exists(test_gather_positions "tests/test_gather_positions")
onecat_add_test_if_exists(test_chain_broadcast "tests/test_chain_broadcast")

# ---- Build-Time Hygiene & SM80 Silicon Audit Target ----
get_filename_component(R80_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
find_program(R80_BIN
  NAMES r80 onecat
  HINTS
    "${R80_REPO_ROOT}/crates/target/release"
    "${R80_REPO_ROOT}/target/release"
    "${CMAKE_BINARY_DIR}/../cargo-target/release"
  DOC "Path to compiled r80 pure-Rust binary"
)
if(NOT R80_BIN)
  set(R80_BIN "r80" CACHE FILEPATH "Path to compiled r80 pure-Rust binary" FORCE)
endif()

add_custom_target(v2_audit
  COMMAND bash "${R80_REPO_ROOT}/tools/v2/check_v2_hygiene.sh"
          --all "${R80_REPO_ROOT}" "${CMAKE_BINARY_DIR}"
  COMMAND "${CMAKE_COMMAND}" -E env
          "LD_LIBRARY_PATH=$<TARGET_FILE_DIR:r80_sm80>:$ENV{LD_LIBRARY_PATH}"
          "${R80_BIN}" audit-ptx "$<TARGET_FILE:r80_sm80>" --strict
  DEPENDS r80_sm80
  WORKING_DIRECTORY "${R80_REPO_ROOT}"
  COMMENT "Running r80 source/ELF hygiene gate & SM80 PTX/SASS zero-spill audit"
  VERBATIM
)
