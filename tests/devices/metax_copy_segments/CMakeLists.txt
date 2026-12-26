cmake_minimum_required(VERSION 3.20)
project(MetaxCopySegments LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
add_executable(metax_copy_segments main.cc)
target_link_libraries(metax_copy_segments PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_copy_segments
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/native/copy")
infiniops_attach_provider(TARGET metax_copy_segments
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/ops/movement/copy/packed.cc")

enable_testing()
add_test(NAME metax_copy_segments COMMAND metax_copy_segments 0)
