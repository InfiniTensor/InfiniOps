if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX SafeSoftmax requires the MACA SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../training_backend.h ../common/primary_handle.h
  REQUIRES_CONTRACTS reduction/safe_softmax reduction/softmax
  SOURCES safe_softmax.cc LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_safe_softmax PRIVATE -x maca -std=c++17)
