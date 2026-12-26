cmake_minimum_required(VERSION 3.20)
project(MetaxAddmmConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)
add_executable(metax_addmm main.cc)
target_link_libraries(metax_addmm PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_addmm ROOT
  "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/linear_algebra/addmm/strided.cc")
enable_testing()
add_test(NAME metax_addmm COMMAND metax_addmm)
