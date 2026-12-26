include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
if(NOT INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  message(FATAL_ERROR "The BF16 gated activation package requires mtp_592")
endif()
option(INFINIOPS_CAMBRICON_GATE_BATCH_ROWS "Batch short pitched BF16 gate rows on mtp_592" OFF)
option(INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_FORWARD "Batch short gate rows in forward" OFF)
option(INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_BACKWARD "Batch short gate rows in backward" OFF)
set(_gate_flags)
if(INFINIOPS_CAMBRICON_GATE_BATCH_ROWS OR INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_FORWARD OR
   INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_BACKWARD)
  list(APPEND _gate_flags -DINFINIOPS_CAMBRICON_GATE_BATCH_ROWS)
  if(NOT INFINIOPS_CAMBRICON_GATE_BATCH_ROWS)
    if(NOT INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_BACKWARD)
      list(APPEND _gate_flags -DINFINIOPS_CAMBRICON_GATE_FORWARD_ONLY)
    elseif(NOT INFINIOPS_CAMBRICON_GATE_BATCH_ROWS_FORWARD)
      list(APPEND _gate_flags -DINFINIOPS_CAMBRICON_GATE_BACKWARD_ONLY)
    endif()
  endif()
endif()
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-gated-activation.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS ${_gate_flags} -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/kernel.h"
          "${CMAKE_CURRENT_LIST_DIR}/../activations/ordered_tanh.mlu.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_gated_activation_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_gated_activation_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  PRIVATE_HEADERS kernel.h kernel.mlu ../activations/ordered_tanh.mlu.h ../common/Toolchain.cmake
  SOURCES provider.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_gated_activation_kernel InfiniRT::BackendRuntime)
option(INFINIOPS_CAMBRICON_GATED_ACTIVATION_DEFAULT
       "Use the paired BANG gated activation providers for implicit selection" OFF)
if(INFINIOPS_CAMBRICON_GATED_ACTIVATION_DEFAULT)
  target_compile_definitions(infiniops_package_cambricon_bang_gated_activation
    PRIVATE INFINIOPS_CAMBRICON_GATED_ACTIVATION_DEFAULT)
endif()
