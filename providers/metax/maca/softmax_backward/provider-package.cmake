if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX SoftmaxBackward requires the MACA InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
if(InfiniRT_METAX_ROOT)
  set(_metax_root "${InfiniRT_METAX_ROOT}")
else()
  set(_metax_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_metax_root}")
if(NOT EXISTS "${_metax_root}/lib/libmcdnn.so")
  message(FATAL_ERROR "MetaX SoftmaxBackward requires libmcdnn.so")
endif()
infiniops_add_provider_package(NAME metax_maca_softmax_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/softmax_backward SOURCES softmax_backward.cc
  PRIVATE_HEADERS ../common/primary_handle.h ../common/synchronous_dnn.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_root}/include" LINK_LIBRARIES InfiniRT::BackendRuntime "${_metax_root}/lib/libmcdnn.so")
