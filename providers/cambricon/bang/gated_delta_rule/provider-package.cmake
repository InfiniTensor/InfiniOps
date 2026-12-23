include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedKernel.cmake")
set(_gated_delta_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-bang-gated-delta-rule")
file(MAKE_DIRECTORY "${_gated_delta_dir}/native/cambricon")
file(CONFIGURE OUTPUT "${_gated_delta_dir}/native/cambricon/data_type_.h" CONTENT "")
infiniops_add_cambricon_bang_kernel(infiniops_cambricon_gated_delta_rule_kernel
  gated_delta_rule "${CMAKE_CURRENT_LIST_DIR}" "${_gated_delta_dir}"
  USES_SOURCE_HEADERS SOURCE "${CMAKE_CURRENT_LIST_DIR}/submission.mlu"
  "${CMAKE_CURRENT_LIST_DIR}/submission.h")
infiniops_add_provider_package(
  NAME cambricon_bang_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  SOURCES provider.cc LANGUAGES CXX
  PRIVATE_HEADERS ../../../common/gated_delta_workspace.h ../../../common/workspace.h submission.h submission.mlu ../common/PinnedKernel.cmake
  LINK_LIBRARIES infiniops_cambricon_gated_delta_rule_kernel InfiniRT::BackendRuntime)
