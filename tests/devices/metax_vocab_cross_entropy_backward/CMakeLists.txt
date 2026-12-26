cmake_minimum_required(VERSION 3.20)
project(MetaxVocabBackwardConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "Select mxcc for the MetaX VocabCrossEntropyBackward kernel tests")
endif()
add_executable(metax_vocab_cross_entropy_backward main.cc)
target_link_libraries(metax_vocab_cross_entropy_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_vocab_cross_entropy_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/vocab_cross_entropy")
target_link_options(metax_vocab_cross_entropy_backward PRIVATE "-Wl,--wrap=mcLaunchKernel")
enable_testing()
add_test(NAME metax_vocab_cross_entropy_backward COMMAND metax_vocab_cross_entropy_backward)
