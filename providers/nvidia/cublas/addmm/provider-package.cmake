if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Addmm requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
set(INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES "1048576" CACHE STRING
  "Maximum workspace bytes for the FP32 Addmm bias epilogue heuristic")
if(NOT INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES MATCHES "^(0|[1-9][0-9]*)$" OR
   INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES GREATER 17179869184)
  message(FATAL_ERROR "Addmm workspace limit must be an integer from 0 to 17179869184 bytes")
endif()
infiniops_add_provider_package(NAME nvidia_cublas_addmm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/cuda_style/addmm/layout.cuh ../../../common/workspace.h
    ../common/handle_owner.h ../gemm/submission.h ../../../common/checked_create.h
  REQUIRES_CONTRACTS linear_algebra/addmm
  SOURCES addmm.cc layout.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver)
target_compile_definitions(infiniops_package_nvidia_cublas_addmm PRIVATE
  INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES=${INFINIOPS_NVIDIA_CUBLASLT_WORKSPACE_LIMIT_BYTES}ULL)
