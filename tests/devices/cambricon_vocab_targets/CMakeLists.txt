cmake_minimum_required(VERSION 3.18)
project(CambriconVocabTargets LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_vocab_targets consumer.cc)
target_compile_features(cambricon_vocab_targets PRIVATE cxx_std_17)
target_include_directories(cambricon_vocab_targets PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_vocab_targets PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
