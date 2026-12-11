find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_silu_and_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_and_mul
  SOURCES silu_and_mul.cc LANGUAGES CXX
  LINK_LIBRARIES OpenMP::OpenMP_CXX)
