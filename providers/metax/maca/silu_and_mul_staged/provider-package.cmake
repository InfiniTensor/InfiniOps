if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX staged SiLU requires the MACA SDK and mxcc")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
if(METAX_LINKED_SDK_ROOT)
  set(_metax_staged_root "${METAX_LINKED_SDK_ROOT}")
elseif(InfiniRT_METAX_ROOT)
  set(_metax_staged_root "${InfiniRT_METAX_ROOT}")
else()
  set(_metax_staged_root "$ENV{MACA_PATH}")
endif()
infiniops_verify_maca_sdk("${_metax_staged_root}")
infiniops_add_provider_package(NAME metax_maca_silu_and_mul_staged ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_and_mul_staged_v2 SOURCES silu_and_mul_staged.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_staged_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_silu_and_mul_staged PRIVATE -x maca -std=c++17)
