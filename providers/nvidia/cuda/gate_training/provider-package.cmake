if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Gate training requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_gate_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/sigmoid_backward activation/softplus activation/softplus_backward
    reduction/cumsum movement/flip_axis arithmetic/clamp_scalar arithmetic/is_inf arithmetic/is_nan
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/gate_training/gate_training.cuh
    ../../../common/cuda_style/gate_training/axis_transform.cuh
    ../../../common/cuda_style/gate_training/classify_clamp.cuh
  SOURCES gate_training.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
