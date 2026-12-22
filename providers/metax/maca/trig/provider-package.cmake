if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX trig requires MACA")
endif()
infiniops_add_provider_package(NAME metax_maca_trig ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/cos arithmetic/sin
  SOURCES trig.cc LANGUAGES CXX CUDA_RUNTIME maca LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_trig PRIVATE -x maca -std=c++17)
