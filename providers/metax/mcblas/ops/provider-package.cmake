# Keep mcBLAS linkage local to optional source implementations.
if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX mcBLAS implementations require mxcc and a MACA InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../maca/VerifySDK.cmake")
if(METAX_LINKED_SDK_ROOT)
  set(_mcblas_root "${METAX_LINKED_SDK_ROOT}")
elseif(InfiniRT_METAX_ROOT)
  set(_mcblas_root "${InfiniRT_METAX_ROOT}")
else()
  set(_mcblas_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_mcblas_root}")
infiniops_add_implementation_tree(NAME metax_mcblas DEVICE metax
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc LANGUAGES CXX
  CUDA_RUNTIME maca COMPILE_OPTIONS -x maca -std=c++17
  PRIVATE_HEADERS ../../maca/common/primary_handle.h ../../maca/gemm/submission.h ../../maca/stream_context.h
  INCLUDE_DIRS "${_mcblas_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_mcblas_root}/lib/libmcblas.so")
