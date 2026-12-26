cmake_minimum_required(VERSION 3.20)
project(MetaXMulScalarContiguous LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_mul_scalar_contiguous main.cc)
target_link_libraries(metax_mul_scalar_contiguous PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
target_link_options(metax_mul_scalar_contiguous PRIVATE "-Wl,--wrap=mcLaunchKernel")
infiniops_attach_provider(TARGET metax_mul_scalar_contiguous
  ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../providers/metax/maca/ops/arithmetic/mul_scalar/impl_0001.cc")
enable_testing()
add_test(NAME metax_mul_scalar_contiguous COMMAND metax_mul_scalar_contiguous)
