if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX MulInteger requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_mul_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul_integer
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/mul_integer/kernel.cuh
  SOURCES mul_integer.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_mul_integer PRIVATE -x maca -std=c++17)
