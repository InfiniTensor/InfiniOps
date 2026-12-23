if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX StableSort requires MACA and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_stable_sort ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/stable_sort
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/stable_sort/kernel.cuh
  SOURCES stable_sort.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_stable_sort PRIVATE -x maca -std=c++17)
