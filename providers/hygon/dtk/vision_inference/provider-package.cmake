if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon vision inference requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_vision_inference ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/batch_norm_inference spatial/max_pool2d spatial/avg_pool2d
  SOURCES vision_inference.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_vision_inference)
