cmake_minimum_required(VERSION 3.20)
project(MetaxCatConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)

add_executable(metax_cat main.cc)
target_link_libraries(metax_cat PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_cat ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/cat")
enable_testing()
add_test(NAME metax_cat COMMAND metax_cat 0)
