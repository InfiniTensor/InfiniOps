if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX RotaryCache requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX RotaryCache requires an explicitly selected mxcc CXX toolchain")
endif()

infiniops_add_provider_package(NAME metax_maca_rotary_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS position/rotary_cache SOURCES rotary_cache.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_rotary_cache PRIVATE -x maca -std=c++17)
