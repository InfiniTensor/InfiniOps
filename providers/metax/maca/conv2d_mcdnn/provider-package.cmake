if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX mcDNN Conv2d requires the MACA InfiniRT SDK")
endif()
if(NOT INFINIOPS_METAX_MCDNN_ROOT)
  message(FATAL_ERROR "Set INFINIOPS_METAX_MCDNN_ROOT to the MACA SDK root")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
infiniops_verify_maca_sdk("${INFINIOPS_METAX_MCDNN_ROOT}")
if(NOT EXISTS "${INFINIOPS_METAX_MCDNN_ROOT}/include/mcdnn/mcdnn.h" OR
   NOT EXISTS "${INFINIOPS_METAX_MCDNN_ROOT}/lib/libmcdnn.so")
  message(FATAL_ERROR "MetaX mcDNN Conv2d requires mcDNN headers and library")
endif()
option(INFINIOPS_METAX_MCDNN_BIAS "Enable qualified FP32 mcDNN Conv2d channel bias" OFF)
# The source lock must distinguish bias-enabled and bias-free SDKs.
set(_metax_conv2d_bias_lock)
if(INFINIOPS_METAX_MCDNN_BIAS)
  set(_metax_conv2d_bias_lock provider-package.cmake)
endif()
infiniops_add_provider_package(NAME metax_maca_conv2d_mcdnn ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/primary_handle.h ${_metax_conv2d_bias_lock}
  REQUIRES_CONTRACTS spatial/conv2d SOURCES conv2d.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${INFINIOPS_METAX_MCDNN_ROOT}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${INFINIOPS_METAX_MCDNN_ROOT}/lib/libmcdnn.so")
if(INFINIOPS_METAX_MCDNN_BIAS)
  if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
    message(FATAL_ERROR "MetaX Conv2d bias requires the MACA mxcc compiler")
  endif()
  target_compile_options(infiniops_package_metax_maca_conv2d_mcdnn PRIVATE -x maca -std=c++17)
  target_compile_definitions(infiniops_package_metax_maca_conv2d_mcdnn PRIVATE INFINIOPS_METAX_MCDNN_BIAS)
endif()
