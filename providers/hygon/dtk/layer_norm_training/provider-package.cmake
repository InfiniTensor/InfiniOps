if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_layer_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS normalization/layer_norm_training normalization/layer_norm_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/layer_norm_training/kernel.cuh
  SOURCES layer_norm_training.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_layer_norm_training)

option(INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING
  "Allow online comparison of paired BF16 LayerNorm forward on gfx936" OFF)
if(INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Online paired BF16 LayerNorm forward requires gfx936")
  endif()
  target_compile_definitions(infiniops_package_hygon_dtk_layer_norm_training PRIVATE INFINIOPS_HYGON_ONLINE_LAYER_NORM_TRAINING=1)
  set_property(TARGET infiniops_package_hygon_dtk_layer_norm_training APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
endif()
