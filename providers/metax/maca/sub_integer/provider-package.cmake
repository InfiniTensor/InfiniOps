if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX SubInteger requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_sub_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sub_integer
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/sub_integer/kernel.cuh
  SOURCES sub_integer.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_sub_integer PRIVATE -x maca -std=c++17)
