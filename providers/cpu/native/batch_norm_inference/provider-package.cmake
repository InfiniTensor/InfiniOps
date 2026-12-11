infiniops_add_provider_package(NAME cpu_native_batch_norm_inference ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/batch_norm_inference SOURCES batch_norm_inference.cc LANGUAGES CXX)
