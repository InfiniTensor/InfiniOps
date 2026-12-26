cmake_minimum_required(VERSION 3.18)
project(CambriconVocabCrossEntropy LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_vocab_ce consumer.cc)
target_compile_features(cambricon_vocab_ce PRIVATE cxx_std_17)
target_include_directories(cambricon_vocab_ce PRIVATE "$ENV{NEUWARE_HOME}/include")
target_link_libraries(cambricon_vocab_ce PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")

get_filename_component(ops_root "${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
include("${ops_root}/testing/InfiniOpsTesting.cmake")
infiniops_add_native_test_runner(ID cambricon DEVICE cambricon RUNTIME_TARGET InfiniRT::BackendRuntime)
infiniops_add_test_runner(cambricon_vocab_ce_suite RUNNERS cambricon
  CONTRACTS "${ops_root}/contracts/loss/vocab_cross_entropy.json"
            "${ops_root}/contracts/loss/vocab_cross_entropy_backward.json"
  SUITES "${ops_root}/suites/loss/vocab_cross_entropy.json"
         "${ops_root}/suites/loss/vocab_cross_entropy_backward.json")
