cmake_minimum_required(VERSION 3.20)
project(MetaXMaskedFillRows LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK Modern)

add_executable(metax_masked_fill_rows main.cc)
target_link_libraries(metax_masked_fill_rows PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
target_link_options(metax_masked_fill_rows PRIVATE "-Wl,--wrap=mcLaunchKernel")
infiniops_attach_provider(TARGET metax_masked_fill_rows
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/movement/masked_fill_rows/native.cc")

enable_testing()
set(METAX_EXPECTED_PCI "" CACHE STRING "Optional PCI address of the isolated device")
add_test(NAME metax_masked_fill_rows COMMAND metax_masked_fill_rows ${METAX_EXPECTED_PCI})
