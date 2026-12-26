# Optional domain extensions for the packed forward and backward primaries.
include("${CMAKE_CURRENT_LIST_DIR}/../common/Runtime.cmake")
infiniops_resolve_cambricon_cnnl(_headers _cnnl)
find_library(_cnnl_extra NAMES cnnl_extra HINTS "$ENV{NEUWARE_HOME}/lib64" REQUIRED)
include("${CMAKE_CURRENT_LIST_DIR}/../../bang/common/Toolchain.cmake")
infiniops_cambricon_bang_toolchain(_cncc _arch)
set(_lse_obj "${PROJECT_BINARY_DIR}/generated/cambricon-packed-lse.o")
infiniops_compile_bang_object("${_lse_obj}" "${_cncc}"
  FLAGS -c "${_arch}" -O3 -fPIC -Wall -Werror -std=c++17
        "-I$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_LIST_DIR}/lse.mlu"
  DEPENDS "${CMAKE_CURRENT_LIST_DIR}/lse.mlu" "${CMAKE_CURRENT_LIST_DIR}/lse.h")
set_source_files_properties("${_lse_obj}" PROPERTIES GENERATED TRUE EXTERNAL_OBJECT TRUE)
add_library(infiniops_cambricon_packed_lse STATIC "${_lse_obj}")
set_target_properties(infiniops_cambricon_packed_lse PROPERTIES LINKER_LANGUAGE CXX)
infiniops_add_provider_package(NAME cambricon_cnnl_flash_attn_packed ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func attention/flash_attn_varlen_backward
  PRIVATE_HEADERS lse.h lse.mlu ../../bang/common/Toolchain.cmake ../common/runtime.h ../common/workspace.h
  SOURCES provider.cc LANGUAGES CXX INCLUDE_DIRS "${_headers}"
  LINK_LIBRARIES infiniops_cambricon_packed_lse InfiniRT::BackendRuntime "${_cnnl}" "${_cnnl_extra}")
