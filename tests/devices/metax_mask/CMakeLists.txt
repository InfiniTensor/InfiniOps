cmake_minimum_required(VERSION 3.20)
project(MetaXMaskRegression LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_mask main.cc)
target_link_libraries(metax_mask PRIVATE InfiniRT::BackendRuntime)
target_link_options(metax_mask PRIVATE "-Wl,--wrap=mcLaunchKernel" "-Wl,--wrap=mcCtxGetId")
foreach(package activation_ops mask_predicates)
  infiniops_attach_provider(TARGET metax_mask
    ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../providers/metax/maca/${package}")
endforeach()
enable_testing()
add_test(NAME metax_mask COMMAND metax_mask)
