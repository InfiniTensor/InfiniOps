find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_matmul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/matmul
  PRIVATE_HEADERS ../../../common/matmul/layout.h ../common/numeric.h
  SOURCES matmul.cc LANGUAGES CXX
  LINK_LIBRARIES OpenMP::OpenMP_CXX)
