if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_gate_training ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS activation/sigmoid_backward activation/softplus activation/softplus_backward
    reduction/cumsum movement/flip_axis arithmetic/clamp_scalar arithmetic/is_inf arithmetic/is_nan
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/gate_training/gate_training.cuh
    ../../../common/cuda_style/gate_training/axis_transform.cuh
    ../../../common/cuda_style/gate_training/classify_clamp.cuh
  SOURCES gate_training.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_gate_training)
