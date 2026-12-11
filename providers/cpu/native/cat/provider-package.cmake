infiniops_add_provider_package(NAME cpu_native_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat SOURCES cat.cc submission.cc LANGUAGES CXX)
