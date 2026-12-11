infiniops_add_provider_package(NAME cpu_native_avg_pool2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/avg_pool2d SOURCES avg_pool2d.cc LANGUAGES CXX)
