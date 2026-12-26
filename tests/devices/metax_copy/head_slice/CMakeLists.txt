cmake_minimum_required(VERSION 3.20)
project(MetaXHeadSliceRegression LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_copy_head_slice main.cc)
target_link_libraries(metax_copy_head_slice PRIVATE InfiniRT::BackendRuntime)
target_link_options(metax_copy_head_slice PRIVATE "-Wl,--wrap=mcLaunchKernel")
infiniops_attach_provider(TARGET metax_copy_head_slice
  ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../../providers/metax/native/copy")
enable_testing()
add_test(NAME metax_copy_head_slice COMMAND metax_copy_head_slice)
