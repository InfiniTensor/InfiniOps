cmake_minimum_required(VERSION 3.20)
project(MetaXAddRegression LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_add_packed main.cc)
target_link_libraries(metax_add_packed PRIVATE InfiniRT::BackendRuntime)
target_link_options(metax_add_packed PRIVATE "-Wl,--wrap=mcLaunchKernel")
infiniops_attach_provider(TARGET metax_add_packed
  ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../providers/metax/maca/add")
enable_testing()
add_test(NAME metax_add_packed COMMAND metax_add_packed)
