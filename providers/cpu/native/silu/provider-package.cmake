find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_silu ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu
  SOURCES silu.cc LANGUAGES CXX LINK_LIBRARIES OpenMP::OpenMP_CXX)
