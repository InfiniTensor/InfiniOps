if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX gated delta requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_gated_delta_rule ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sequence/gated_delta_rule sequence/gated_delta_rule_backward
  PRIVATE_HEADERS ../../../common/cuda_style/gated_delta_rule/geometry.h
    ../../../common/cuda_style/gated_delta_rule/plan.h
    ../../../common/gated_delta_workspace.h ../../../common/workspace.h
    ../../../common/cuda_style/gated_delta_rule/scan.cuh
  SOURCES provider.cc submission.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_gated_delta_rule PRIVATE -x maca -std=c++17)
