if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA fused delta gating requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_fused_gated_delta_net_gating ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/fused_gated_delta_net_gating
  SOURCES fused_gated_delta_net_gating.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
