if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA grouped MoE gate requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_moe_fused_gate ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS moe/moe_fused_gate
  SOURCES moe_fused_gate.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
