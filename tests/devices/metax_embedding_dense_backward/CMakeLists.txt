cmake_minimum_required(VERSION 3.20)
project(MetaxEmbeddingDenseBackward LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern ProviderSDK)
add_executable(metax_embedding_dense_backward main.cc)
target_link_libraries(metax_embedding_dense_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_embedding_dense_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/embedding_dense_backward")

enable_testing()
add_test(NAME metax_embedding_dense_backward COMMAND metax_embedding_dense_backward 0)
