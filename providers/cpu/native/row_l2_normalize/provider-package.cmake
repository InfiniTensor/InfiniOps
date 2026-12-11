find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_row_l2_normalize ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/row_l2_normalize
  SOURCES row_l2_normalize.cc LANGUAGES CXX
  LINK_LIBRARIES OpenMP::OpenMP_CXX)
