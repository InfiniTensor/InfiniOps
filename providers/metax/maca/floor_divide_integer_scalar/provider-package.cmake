if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX FloorDivideIntegerScalar requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_floor_divide_integer_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/floor_divide_integer_scalar
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh
  SOURCES floor_divide_integer_scalar.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_floor_divide_integer_scalar PRIVATE -x maca -std=c++17)
