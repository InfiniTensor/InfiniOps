infiniops_add_provider_package(NAME cpu_native_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm SOURCES rms_norm.cc LANGUAGES CXX)
