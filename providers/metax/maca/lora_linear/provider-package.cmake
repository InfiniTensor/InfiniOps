if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX LoRA requires the MACA SDK and mxcc")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
set(_lora_root "${InfiniRT_METAX_ROOT}")
if(METAX_LINKED_SDK_ROOT)
  set(_lora_root "${METAX_LINKED_SDK_ROOT}")
elseif(NOT _lora_root)
  set(_lora_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_lora_root}")
infiniops_add_provider_package(NAME metax_maca_lora_linear ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../stream_context.h ../common/primary_handle.h ../gemm/submission.h rank8.h
  REQUIRES_CONTRACTS linear_algebra/lora_linear linear_algebra/lora_linear_backward
  SOURCES lora_linear.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_lora_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_lora_root}/lib/libmcblas.so")
target_compile_options(infiniops_package_metax_maca_lora_linear PRIVATE -x maca -std=c++17)
