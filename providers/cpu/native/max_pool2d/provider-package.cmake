infiniops_add_provider_package(NAME cpu_native_max_pool2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/max_pool2d SOURCES max_pool2d.cc LANGUAGES CXX)
