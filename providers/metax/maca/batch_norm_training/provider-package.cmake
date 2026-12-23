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
  REQUIRES_CONTRACTS normalization/batch_norm_training normalization/batch_norm_backward_v2
  SOURCES batch_norm_training.cc LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${INFINIOPS_METAX_MCDNN_ROOT}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${INFINIOPS_METAX_MCDNN_ROOT}/lib/libmcdnn.so")
