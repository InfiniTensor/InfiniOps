cmake_minimum_required(VERSION 3.20)
project(MetaXMaskedFillScalarRegression LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK Modern)

add_executable(metax_masked_fill_scalar main.cc)
target_link_libraries(metax_masked_fill_scalar PRIVATE InfiniRT::BackendRuntime)
target_link_options(metax_masked_fill_scalar PRIVATE "-Wl,--wrap=mcLaunchKernel")
infiniops_attach_provider(TARGET metax_masked_fill_scalar
  ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../providers/metax/maca/masked_fill_scalar")
enable_testing()
set(METAX_EXPECTED_PCI "" CACHE STRING "Optional PCI address of the isolated device")
add_test(NAME metax_masked_fill_scalar COMMAND metax_masked_fill_scalar ${METAX_EXPECTED_PCI})
