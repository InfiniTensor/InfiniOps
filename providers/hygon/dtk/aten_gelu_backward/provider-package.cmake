include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")

set(_gelub_header "${HYGON_LINKED_TORCH_ROOT}/include/ATen/ops/gelu_backward_cuda_dispatch.h")
file(SHA256 "${_gelub_header}" _gelub_hash)
if(NOT _gelub_hash STREQUAL "93f35459b9d82dc86336eaada06d927e9de7433b5b4fbbdcdd2a2c1b2a66706d")
  message(FATAL_ERROR "Expected DTK 26.04 Torch 2.9 GELU backward CUDA dispatch header")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_gelub_header}")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_gelu_backward
  gelu_backward.cc activation/gelu_backward)
target_link_libraries(infiniops_package_hygon_dtk_aten_gelu_backward PRIVATE
  "${_hygon_dtk_hip_runtime}")

# Torch headers require host C++, while the saturation fix uses the DTK frontend.
set(_gelub_fix "${CMAKE_CURRENT_LIST_DIR}/saturation.cc")
add_library(infiniops_hygon_gelub_fix STATIC "${_gelub_fix}")
set_target_properties(infiniops_hygon_gelub_fix PROPERTIES POSITION_INDEPENDENT_CODE ON
  CXX_VISIBILITY_PRESET hidden)
target_link_libraries(infiniops_hygon_gelub_fix PRIVATE CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_hygon_gelub_fix)
target_link_libraries(infiniops_package_hygon_dtk_aten_gelu_backward PRIVATE infiniops_hygon_gelub_fix)
set_property(TARGET infiniops_package_hygon_dtk_aten_gelu_backward APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_gelub_fix}")
set_property(TARGET infiniops_package_hygon_dtk_aten_gelu_backward APPEND PROPERTY
  INFINIOPS_PRIVATE_HEADERS saturation.h ../linked_torch/tensor_view.h provider-package.cmake dtk-26.04.sha256)
