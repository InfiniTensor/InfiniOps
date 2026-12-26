cmake_minimum_required(VERSION 3.18)
project(CambriconEmbeddingDenseBackward LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_embedding_dense_backward consumer.cc)
target_compile_features(cambricon_embedding_dense_backward PRIVATE cxx_std_17)
target_include_directories(cambricon_embedding_dense_backward PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_embedding_dense_backward PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
