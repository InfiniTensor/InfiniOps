include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")

infiniops_hygon_hip_archive(infiniops_hygon_gdr_archive "${CMAKE_CURRENT_LIST_DIR}/device.hip"
  "${CMAKE_CURRENT_LIST_DIR}/gdr.h"
  "${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/gated_delta_rule/geometry.h"
  "${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/gated_delta_rule/scan.cuh")

infiniops_add_provider_package(NAME hygon_hip_gated_delta ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  PRIVATE_HEADERS ../../../common/gated_delta_workspace.h ../../../common/workspace.h gdr.h device.hip ../Runtime.cmake
    ../../../common/cuda_style/gated_delta_rule/geometry.h
    ../../../common/cuda_style/gated_delta_rule/plan.h
    ../../../common/cuda_style/gated_delta_rule/scan.cuh
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME hygon_hip
  LINK_LIBRARIES infiniops_hygon_gdr_archive InfiniRT::BackendRuntime)
