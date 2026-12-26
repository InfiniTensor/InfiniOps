if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "QkRmsRope requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_qk_rms_rope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/qk_rms_rope normalization/qk_rms_rope_backward
  SOURCES qk_rms_rope.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../../../common/workspace.h ../common/active_stream.h ../common/direct_stream.h
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
