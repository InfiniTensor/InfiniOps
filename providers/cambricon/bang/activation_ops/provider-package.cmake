include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
# Only the MLU590 toolchain has passed the exhaustive FP32-order and BF16 tests.
set(_activation_options)
if(INFINIOPS_CAMBRICON_BANG_ARCH STREQUAL "mtp_592")
  list(APPEND _activation_options -DINFINIOPS_CAMBRICON_ORDERED_TANH_BWD
       -DINFINIOPS_CAMBRICON_VECTOR_SIGMOID_BWD)
endif()
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-activation.o")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS -c "${_arch}" ${_activation_options} -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu" "${CMAKE_CURRENT_LIST_DIR}/kernel.h")
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_activation_ops_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_activation_ops_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_activation_ops ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/softplus activation/softplus_backward activation/sigmoid_backward activation/gelu_backward
  SOURCES provider.cc LANGUAGES CXX
  LINK_LIBRARIES infiniops_cambricon_activation_ops_kernel InfiniRT::BackendRuntime)
set_property(TARGET infiniops_package_cambricon_bang_activation_ops APPEND PROPERTY
  INFINIOPS_PROVIDER_SOURCES "${CMAKE_CURRENT_LIST_DIR}/kernel.h" "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
