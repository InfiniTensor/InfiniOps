if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Embedding requires the NVIDIA InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_NVIDIA_EMBEDDING_PINNED_OPS)
  set(INFINIOPS_NVIDIA_EMBEDDING_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the NVIDIA Embedding kernel")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../PinnedInputs.cmake")
set(_nvidia_embedding_native "${PROJECT_BINARY_DIR}/generated/nvidia-embedding-fixed")
infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_EMBEDDING_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_nvidia_embedding_native}" "Embedding")

infiniops_add_provider_package(NAME nvidia_cuda_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS indexing/embedding
  SOURCES embedding.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${_nvidia_embedding_native}" LINK_LIBRARIES CUDA::cudart)
