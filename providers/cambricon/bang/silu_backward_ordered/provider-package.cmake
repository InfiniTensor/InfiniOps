include("${CMAKE_CURRENT_LIST_DIR}/../common/Toolchain.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../cnnl/common/Runtime.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
set(_obj "${PROJECT_BINARY_DIR}/generated/cambricon-silu-backward-ordered.o")
set(_src "${CMAKE_CURRENT_LIST_DIR}/kernel.mlu")
set(_deps ../ops/activation/silu_backward/cropped.h ../ops/numeric.h ../ops/device.h)
set(_inputs ${_deps})
list(TRANSFORM _inputs PREPEND "${CMAKE_CURRENT_LIST_DIR}/")
infiniops_compile_bang_object("${_obj}" "${_cncc}"
  FLAGS -c "${_arch}" -O3 -fPIC -std=c++17 "-I$ENV{NEUWARE_HOME}/include" "${_src}"
  DEPENDS "${_src}" ${_inputs})
set_source_files_properties("${_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_silu_backward_ordered_kernel STATIC "${_obj}")
set_target_properties(infiniops_cambricon_silu_backward_ordered_kernel PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(
  NAME cambricon_bang_silu_backward_ordered ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_backward SOURCES provider.cc LANGUAGES CXX
  PRIVATE_HEADERS kernel.mlu ${_deps} INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES infiniops_cambricon_silu_backward_ordered_kernel InfiniRT::BackendRuntime "${_cnnl}")
