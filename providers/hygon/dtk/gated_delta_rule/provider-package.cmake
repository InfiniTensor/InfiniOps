if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/gated_delta_rule/geometry.h
    ../../../common/cuda_style/gated_delta_rule/plan.h
    ../../../common/gated_delta_workspace.h ../../../common/workspace.h
    ../../../common/cuda_style/gated_delta_rule/scan.cuh
  SOURCES provider.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_gated_delta_rule)
if(INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  target_compile_definitions(infiniops_package_hygon_dtk_gated_delta_rule PRIVATE INFINIOPS_DTK_DELTA_GFX936=1)
endif()
