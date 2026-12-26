cmake_minimum_required(VERSION 3.20)
project(MetaXBoolAndRegression LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_bool_and main.cc)
target_link_libraries(metax_bool_and PRIVATE InfiniRT::BackendRuntime)
target_link_options(metax_bool_and PRIVATE "-Wl,--wrap=mcLaunchKernel" "-Wl,--wrap=mcCtxGetId")
infiniops_attach_provider(TARGET metax_bool_and
  ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../../providers/metax/maca/mask_predicates")
enable_testing()
add_test(NAME metax_bool_and COMMAND metax_bool_and)
