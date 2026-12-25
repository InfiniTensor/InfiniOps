# The standalone baseline also builds on compilers without OpenMP.
# Explicit native and fixed-product recipes keep their parallel kernel.
if(NOT _builtin_numeric_add)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()
infiniops_add_provider_package(NAME cpu_native_add ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add
  SOURCES add.cc LANGUAGES CXX)
if(NOT _builtin_numeric_add)
  target_link_libraries(infiniops_package_cpu_native_add PRIVATE OpenMP::OpenMP_CXX)
endif()
