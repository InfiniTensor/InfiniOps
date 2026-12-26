include("${CMAKE_CURRENT_LIST_DIR}/../linked_torch/TorchProvider.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")

set(_copy_header "${HYGON_LINKED_TORCH_ROOT}/include/ATen/ops/copy_ops.h")
file(SHA256 "${_copy_header}" _copy_header_hash)
if(NOT _copy_header_hash STREQUAL "81577c12497911f350871cc8ac473f56005fb9bcfa3e5793d55c98ad4f6de03f")
  message(FATAL_ERROR "Expected DTK 26.04 Torch 2.9 Copy dispatch declarations")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_copy_header}")
infiniops_hygon_linked_torch_provider(hygon_dtk_aten_copy copy.cc movement/copy)
target_link_libraries(infiniops_package_hygon_dtk_aten_copy PRIVATE
  "${_hygon_dtk_hip_runtime}")
