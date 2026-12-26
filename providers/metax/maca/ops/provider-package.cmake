if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX source implementations require the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX source implementations require an explicitly selected mxcc CXX toolchain")
endif()
infiniops_add_implementation_tree(NAME metax_maca DEVICE metax
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  CUDA_RUNTIME maca COMPILE_OPTIONS -x maca -std=c++17
  PRIVATE_HEADERS linear_algebra/gemm/rank_eight.h ../stream_context.h ../mul/context.h
                  ../common/primary_handle.h ../training_backend.h ../../../common/copy/transfer.h
  LINK_LIBRARIES InfiniRT::BackendRuntime)
