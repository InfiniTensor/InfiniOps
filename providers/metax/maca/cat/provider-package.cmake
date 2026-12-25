if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Cat requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat SOURCES cat.cc LANGUAGES CXX CUDA_RUNTIME maca
  PRIVATE_HEADERS ../../../common/cuda_style/copy/cat.cuh
    ../../../common/copy/contiguous_cat.h ../../../common/copy/transfer.h
    ../../../common/copy/rows.h
    ../../../common/cuda_style/copy/rows.cuh
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_cat PRIVATE -x maca -std=c++17)
