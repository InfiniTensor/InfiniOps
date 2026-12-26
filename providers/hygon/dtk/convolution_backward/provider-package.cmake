if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon convolution backward requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/HostCompiler.cmake")
if(NOT HYGON_DTK_MIOPEN_ROOT OR
   NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/include/miopen/miopen.h" OR NOT EXISTS "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
  message(FATAL_ERROR "Hygon convolution backward requires DTK MIOpen headers and library")
endif()
infiniops_add_provider_package(NAME hygon_dtk_convolution_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/convolution_backward
  PRIVATE_HEADERS ../../../common/workspace.h ../../../common/deterministic_convolution_backward/groups.h
    ../../../common/deterministic_convolution_backward/kernels.h deterministic.h deterministic.cc
  SOURCES convolution_backward.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" "${HYGON_DTK_MIOPEN_ROOT}/include"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}" "${HYGON_DTK_MIOPEN_ROOT}/lib/libMIOpen.so")
infiniops_hygon_linked_host_compiler(infiniops_package_hygon_dtk_convolution_backward)

# The MIOpen wrapper uses the host compiler. Its launch reference pulls the
# separately compiled DTK object into the final provider assembly.
add_library(infiniops_hygon_conv_backward_device STATIC "${CMAKE_CURRENT_LIST_DIR}/deterministic.cc")
set_target_properties(infiniops_hygon_conv_backward_device PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(infiniops_hygon_conv_backward_device PRIVATE "${_hygon_dtk_include}")
infiniops_hygon_dtk_device_code(infiniops_hygon_conv_backward_device)
target_link_libraries(infiniops_package_hygon_dtk_convolution_backward INTERFACE
  infiniops_hygon_conv_backward_device)
