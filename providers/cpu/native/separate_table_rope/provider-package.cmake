find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_separate_table_rope ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS position/separate_table_rope
  SOURCES separate_table_rope.cc LANGUAGES CXX LINK_LIBRARIES OpenMP::OpenMP_CXX)
