infiniops_add_provider_package(NAME cpu_native_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm SOURCES gemm.cc LANGUAGES CXX)
set_property(TARGET infiniops_package_cpu_native_gemm PROPERTY INFINIOPS_REQUIRED_TEST_SUITES cpu=linear_algebra/gemm)
