if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA RMSNorm training requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_rms_norm_with_stats
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm_with_stats normalization/rms_norm_backward
  SOURCES training.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS provider-package.cmake ../common/active_stream.h
    ../../../common/aten/operators/gpu/norms.inl
    ../../../common/aten/operators/gpu/norms.h
    ../../../common/aten/operators/gpu/bfloat16.h
    ../../../common/aten/operators/gpu/norm_reduce.h
  LINK_LIBRARIES CUDA::cuda_driver CUDA::cudart)
