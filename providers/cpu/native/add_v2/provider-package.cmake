find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_add_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add_v2
  SOURCES add_v2.cc LANGUAGES CXX LINK_LIBRARIES OpenMP::OpenMP_CXX)
