if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX Cast requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS conversion/cast PRIVATE_HEADERS ../../../common/cuda_style/mask_cast/convert.cuh
  SOURCES cast.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_cast PRIVATE -x maca -std=c++17)
