find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_mul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul arithmetic/mul_scalar
  SOURCES mul.cc LANGUAGES CXX LINK_LIBRARIES OpenMP::OpenMP_CXX)
