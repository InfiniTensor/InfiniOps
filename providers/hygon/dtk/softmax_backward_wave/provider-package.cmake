include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_softmax_backward_wave ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax_backward SOURCES wave.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_softmax_backward_wave)

option(INFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD
  "Allow online comparison of ordered FP32 Softmax backward on gfx936" OFF)
if(INFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD)
  if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
    message(FATAL_ERROR "Online ordered FP32 Softmax backward requires gfx936")
  endif()
  target_compile_definitions(infiniops_package_hygon_dtk_softmax_backward_wave PRIVATE INFINIOPS_HYGON_ONLINE_SOFTMAX_BACKWARD=1)
  set_property(TARGET infiniops_package_hygon_dtk_softmax_backward_wave APPEND PROPERTY
    INFINIOPS_PRIVATE_HEADERS provider-package.cmake)
endif()
