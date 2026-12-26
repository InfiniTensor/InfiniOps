include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-threshold-backward")
file(MAKE_DIRECTORY "${_dir}/native/cambricon")
file(WRITE "${_dir}/native/cambricon/data_type_.h" "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_threshold_backward_kernel threshold_backward
  "${CMAKE_CURRENT_LIST_DIR}" "${_dir}" USES_SOURCE_HEADERS
  SOURCE "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/launch.h")
infiniops_add_provider_package(NAME cambricon_bang_threshold_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS kernel.mlu
  REQUIRES_CONTRACTS activation/threshold_backward SOURCES threshold_backward.cc LANGUAGES CXX
  INCLUDE_DIRS "$ENV{NEUWARE_HOME}/include"
  LINK_LIBRARIES infiniops_cambricon_threshold_backward_kernel InfiniRT::BackendRuntime)
