if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "BlockHistoryAttention requires the nvidia InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_sdk_root "${PROJECT_BINARY_DIR}/generated/nvidia_cuda_block_history_attention")
get_filename_component(_sdk_manifest "${CMAKE_CURRENT_LIST_DIR}/../common/direct-inputs.sha256" ABSOLUTE)
infiniops_stage_cuda_style_inputs("" "${_sdk_manifest}"
  "${_sdk_root}" "BlockHistoryAttention")
infiniops_add_provider_package(NAME nvidia_cuda_block_history_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/block_history_attention
  SOURCES block_history_attention.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS
    ../../../common/gpu/sequence/block_history_attention_kernel.cuh
    ../../../common/cuda_style/block_history_attention/kernel.cuh
    ../../../common/cuda_style/block_history_attention/submission.h
    ../../../common/cuda_style/direct_plan.h
    ../common/direct-inputs.sha256
    ../../../common/cuda_style/PinnedInputs.cmake
    ../../../common/cuda_style/block_math.cuh
    ../common/active_stream.h
    ../common/direct_stream.h
  INCLUDE_DIRS "${_sdk_root}"
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
