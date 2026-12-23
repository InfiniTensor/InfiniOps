if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MoE alignment requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_moe_align_block_size ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/moe_align_block_size
  SOURCES moe_align_block_size.cc submission.cu LANGUAGES CXX CUDA
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/moe_align_block_size/pinned"
  LINK_LIBRARIES CUDA::cudart)
