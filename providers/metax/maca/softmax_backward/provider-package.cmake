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
  PRIVATE_HEADERS rows.cuh ordered.cuh ../training_backend.h ../common/primary_handle.h ../common/synchronous_dnn.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_root}/include" LINK_LIBRARIES InfiniRT::BackendRuntime "${_metax_root}/lib/libmcdnn.so")

# Keep the original mcDNN path for host-only builds of this package.
if(CMAKE_CXX_COMPILER MATCHES "mxcc")
  target_compile_options(infiniops_package_metax_maca_softmax_backward PRIVATE -x maca -std=c++17)
  target_compile_definitions(infiniops_package_metax_maca_softmax_backward PRIVATE INFINIOPS_METAX_SOFTMAX_BACKWARD_ROWS)
endif()
