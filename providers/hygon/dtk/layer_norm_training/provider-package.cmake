if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/layer_norm_training/kernel.cuh
  SOURCES layer_norm_training.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_layer_norm_training)
