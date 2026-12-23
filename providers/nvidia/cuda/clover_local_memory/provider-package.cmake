if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CloverLocalMemory requires the nvidia InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/nvidia_cuda_clover_local_memory")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "CloverLocalMemory")
infiniops_add_provider_package(NAME nvidia_cuda_clover_local_memory ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/clover_local_memory
  SOURCES clover_local_memory.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS
    ../../../common/cuda_style/clover_local_memory/kernel.cuh
    ../../../common/cuda_style/clover_local_memory/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../../../common/cuda_style/clover_common.cuh
    ../common/active_stream.h
    ../common/direct_stream.h
  INCLUDE_DIRS "${_sdk_root}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
