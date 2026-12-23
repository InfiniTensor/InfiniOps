if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX SiLU backward requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_silu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_backward SOURCES silu_backward.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_silu_backward PRIVATE -x maca -std=c++17)
set(_stream_context "${CMAKE_CURRENT_LIST_DIR}/../stream_context.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_stream_context}")
set_property(TARGET infiniops_package_metax_maca_silu_backward APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${_stream_context}")
