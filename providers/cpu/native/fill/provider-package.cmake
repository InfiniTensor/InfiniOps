infiniops_add_provider_package(NAME cpu_native_fill ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS creation/fill SOURCES fill.cc LANGUAGES CXX)
