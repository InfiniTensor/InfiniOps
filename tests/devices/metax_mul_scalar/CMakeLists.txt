cmake_minimum_required(VERSION 3.20)
project(MetaxMulScalarConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
set(INFINIOPS_FILES_metax_maca
    arithmetic/mul_scalar/impl_0001.cc
    arithmetic/mul_scalar/storage.cc
    arithmetic/mul_scalar/strided.cc)
add_executable(metax_mul_scalar main.cc)
target_link_libraries(metax_mul_scalar PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_mul_scalar
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops")
target_link_options(metax_mul_scalar PRIVATE "-Wl,--wrap=mcLaunchKernel,--wrap=mcCtxGetId")

set(METAX_MUL_SCALAR_PCI "" CACHE STRING "Expected PCI bus ID of the isolated MetaX device")
if(METAX_MUL_SCALAR_PCI)
  enable_testing()
  add_test(NAME metax_mul_scalar COMMAND metax_mul_scalar "${METAX_MUL_SCALAR_PCI}")
endif()
