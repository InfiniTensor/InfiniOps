infiniops_add_provider_package(NAME cpu_native_onnx_gather ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/onnx_gather SOURCES onnx_gather.cc LANGUAGES CXX)
