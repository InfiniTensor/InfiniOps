if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MoE top-k requires the NVIDIA InfiniRT SDK")
endif()

set(INFINIOPS_NVIDIA_MOE_TOPK_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for NVIDIA MoE top-k")
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_moe_topk_native "${PROJECT_BINARY_DIR}/generated/nvidia-moe-topk-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_MOE_TOPK_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_moe_topk_native}" "MoE top-k")

infiniops_add_provider_package(NAME nvidia_cuda_moe_topk ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS moe/topk_softmax moe/topk_sigmoid
  SOURCES moe_topk.cc submission.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_moe_topk_native}" LINK_LIBRARIES CUDA::cudart)
