include_guard(GLOBAL)

if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "MetaX ATen compatibility requires the LM compatibility declarations")
endif()

set(METAX_ATEN_FIXED_SOURCE "" CACHE PATH "Fixed InfiniOps source for MetaX ATen compatibility")
set(_metax_aten_source "${METAX_ATEN_FIXED_SOURCE}")
if(NOT _metax_aten_source)
  set(_metax_aten_source "${META_LINKED_FIXED_SOURCE}")
endif()
set(_metax_aten_maca "${CMAKE_CURRENT_LIST_DIR}/../../../../providers/metax/maca")
include("${_metax_aten_maca}/linked_torch/TorchProvider.cmake")

infiniops_add_provider_package(NAME metax_legacy_aten_alternates ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/add_v2 linear_algebra/gemm position/rotary_embedding
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${PROJECT_BINARY_DIR}/generated/compat/include")
infiniops_configure_metax_linked_torch(infiniops_package_metax_legacy_aten_alternates)

foreach(_route IN ITEMS add gemm rotary_embedding)
  if(NOT TARGET infiniops_package_metax_maca_aten_${_route})
    string(TOUPPER "${_route}" _metax_aten_route_name)
    if(_route STREQUAL "rotary_embedding")
      set(_metax_aten_route_name ROTARY)
    endif()
    set(_metax_aten_pin "INFINIOPS_METAX_ATEN_${_metax_aten_route_name}_PINNED_OPS")
    if(NOT ${_metax_aten_pin})
      set(${_metax_aten_pin} "${_metax_aten_source}")
    endif()
    include("${_metax_aten_maca}/aten_${_route}/provider-package.cmake")
  endif()
endforeach()
