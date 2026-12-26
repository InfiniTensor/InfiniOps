include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-vocab-cross-entropy.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/kernel.h"
          "${CMAKE_CURRENT_LIST_DIR}/vector.mlu.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_vocab_cross_entropy_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_vocab_cross_entropy_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_vocab_cross_entropy ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS loss/vocab_cross_entropy loss/vocab_cross_entropy_backward
  PRIVATE_HEADERS vector.mlu.h
  SOURCES provider.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_vocab_cross_entropy_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_vocab_cross_entropy APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/kernel.h" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
