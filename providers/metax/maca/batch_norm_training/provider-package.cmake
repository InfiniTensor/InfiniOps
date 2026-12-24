if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX BatchNorm requires the MACA InfiniRT SDK")
endif()
if(NOT INFINIOPS_METAX_MCDNN_ROOT)
  message(FATAL_ERROR "Set INFINIOPS_METAX_MCDNN_ROOT to the MACA SDK root")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
infiniops_verify_maca_sdk("${INFINIOPS_METAX_MCDNN_ROOT}")
if(NOT EXISTS "${INFINIOPS_METAX_MCDNN_ROOT}/include/mcdnn/mcdnn.h" OR
   NOT EXISTS "${INFINIOPS_METAX_MCDNN_ROOT}/lib/libmcdnn.so")
  message(FATAL_ERROR "MetaX BatchNorm requires mcDNN headers and library")
endif()
infiniops_add_provider_package(NAME metax_maca_batch_norm_training ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../common/context_guard.h ../common/primary_handle.h ../common/mcdnn_completion.h
    ../../../common/cuda_style/batch_norm/backward.cuh ../../../common/checked_create.h
  REQUIRES_CONTRACTS normalization/batch_norm_training normalization/batch_norm_backward
  SOURCES batch_norm_training.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${INFINIOPS_METAX_MCDNN_ROOT}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${INFINIOPS_METAX_MCDNN_ROOT}/lib/libmcdnn.so")
get_filename_component(_bn_compiler_name "${CMAKE_CXX_COMPILER}" NAME)
if(_bn_compiler_name STREQUAL "mxcc")
  target_compile_definitions(infiniops_package_metax_maca_batch_norm_training PRIVATE INFINIOPS_BN_STRIDED_BACKWARD)
  target_compile_options(infiniops_package_metax_maca_batch_norm_training PRIVATE -x maca -std=c++17)
endif()
