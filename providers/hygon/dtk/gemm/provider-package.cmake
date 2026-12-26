if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon GEMM requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
if(NOT EXISTS "${_hygon_dtk_cublas}")
  message(FATAL_ERROR "Hygon GEMM requires the DTK BLAS library: ${_hygon_dtk_cublas}")
endif()
infiniops_add_provider_package(NAME hygon_dtk_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS qkv.cuh policy.h submission.h handle_policy.h ../../../common/cuda_style/gemm/layout.h
  REQUIRES_CONTRACTS linear_algebra/gemm SOURCES gemm.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_cublas}")

# Preserve the host-only BLAS package for builds without the gfx936 frontend.
get_filename_component(_gemm_frontend "${HYGON_DTK_CUDA_ROOT}/bin/nvcc" REALPATH)
get_filename_component(_gemm_compiler "${CMAKE_CXX_COMPILER}" REALPATH)
option(INFINIOPS_HYGON_SQUARE_BLAS
  "Opt into measured gfx936 BF16 square vision GEMM tiles (BLAS and MMAC)" OFF)
option(INFINIOPS_HYGON_NARROW_BLAS
  "Opt into experimental gfx936 BF16 narrow projections under relaxed precision" OFF)
if(_gemm_compiler STREQUAL _gemm_frontend)
  set(INFINIOPS_HYGON_ARCH "gfx936" CACHE STRING "DTK device image for this build")
endif()
if(_gemm_compiler STREQUAL _gemm_frontend AND INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
  target_link_libraries(infiniops_package_hygon_dtk_gemm PRIVATE "${_hygon_dtk_hip_runtime}")
  infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_gemm)
  target_compile_definitions(infiniops_package_hygon_dtk_gemm PRIVATE INFINIOPS_GEMM_GFX936)
  if(INFINIOPS_HYGON_SQUARE_BLAS)
    target_compile_definitions(infiniops_package_hygon_dtk_gemm PRIVATE INFINIOPS_HYGON_SQUARE_BLAS=1)
    set_property(TARGET infiniops_package_hygon_dtk_gemm APPEND PROPERTY
      INFINIOPS_PRIVATE_HEADERS square.h)
  endif()
  if(INFINIOPS_HYGON_NARROW_BLAS)
    target_compile_definitions(infiniops_package_hygon_dtk_gemm PRIVATE INFINIOPS_HYGON_NARROW_BLAS=1)
    # Make opt-in builds distinguishable in providers.sha256.
    set_property(TARGET infiniops_package_hygon_dtk_gemm APPEND PROPERTY
      INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
  endif()
elseif(INFINIOPS_HYGON_SQUARE_BLAS)
  message(FATAL_ERROR "Square BLAS requires the DTK gfx936 frontend")
elseif(INFINIOPS_HYGON_NARROW_BLAS)
  message(FATAL_ERROR "Narrow BLAS requires the DTK gfx936 frontend")
endif()
