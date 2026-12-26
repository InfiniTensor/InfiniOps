if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA GEMM requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_GEMM_PINNED_OPS)
  set(INFINIOPS_NVIDIA_GEMM_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA GEMM handle")
endif()
if(INFINIOPS_NVIDIA_GEMM_PINNED_OPS)
  # Existing recipes can still verify the original source input.
  include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
  set(_nvidia_gemm_native "${PROJECT_BINARY_DIR}/generated/nvidia-gemm-fixed")
  infiniops_stage_cuda_style_inputs("${INFINIOPS_NVIDIA_GEMM_PINNED_OPS}"
    "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_gemm_native}" "GEMM")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)

infiniops_add_provider_package(NAME nvidia_cublas_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS submission.h ../common/handle_owner.h native-source.sha256
  REQUIRES_CONTRACTS linear_algebra/gemm
  SOURCES gemm.cc LANGUAGES CXX CUDA_RUNTIME nvidia
  LINK_LIBRARIES CUDA::cublas CUDA::cuda_driver)
set_property(TARGET infiniops_package_nvidia_cublas_gemm PROPERTY INFINIOPS_REQUIRED_TEST_SUITES nvidia=linear_algebra/gemm)

option(INFINIOPS_NVIDIA_GEMM_WORKER_LEASE
  "Keep up to two cuBLAS leases on the first primary context until worker exit (no device reset)" OFF)
if(INFINIOPS_NVIDIA_GEMM_WORKER_LEASE)
  target_compile_definitions(infiniops_package_nvidia_cublas_gemm PRIVATE
    INFINIOPS_NVIDIA_GEMM_WORKER_LEASE)
endif()
