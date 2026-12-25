if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Activation operators require NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_activation_ops ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/sigmoid_backward activation/softplus activation/softplus_backward
    reduction/cumsum movement/flip_axis arithmetic/clamp_scalar arithmetic/is_inf arithmetic/is_nan
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/activation_ops/activation_ops.cuh
    ../../../common/cuda_style/activation_ops/axis_transform.cuh
    ../../../common/cuda_style/activation_ops/classify_clamp.cuh
  SOURCES activation_ops.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
