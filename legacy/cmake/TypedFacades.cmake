# The original signature catalog also describes identical facades in other
# products. A pruned checkout may omit it outside its owning profile.
if(INFINIOPS_ENABLE_LM_COMPAT OR INFINIOPS_ENABLE_TUNING)
  file(GLOB_RECURSE _compatibility_maps CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/legacy/lm/mappings/*.json")
endif()

# Extending the source interface is independent of installing a particular
# device provider. Unavailable slots must stay unavailable to CanMake.
option(INFINIOPS_LEGACY_ADDITIONS "Expose additional upstream C++ signatures" OFF)
if(NOT INFINIOPS_LEGACY_ADDITIONS)
  return()
endif()
if(INFINIOPS_ENABLE_LM_COMPAT)
  set(_facade_root "${PROJECT_SOURCE_DIR}/legacy/lm")
  include("${PROJECT_SOURCE_DIR}/profiles/infini_lm/AdditionalContracts.cmake")
else()
  set(_facade_root "${PROJECT_SOURCE_DIR}/legacy/infini_tensor")
  list(APPEND _profile_lock_inputs "${PROJECT_SOURCE_DIR}/legacy/tools/generate_compat.py"
    "${PROJECT_SOURCE_DIR}/legacy/tools/cache_schema.json")
  list(APPEND _profile_public_contracts spatial/max_pool2d indexing/gather_axis)
  if(INFINIOPS_ENABLE_BUILTIN_CPU)
    list(APPEND _profile_platform_packages cpu/native/ops/spatial/max_pool2d/impl_0001.cc cpu/native/ops/indexing/gather_axis/impl_0001.cc)
  endif()
endif()
file(GLOB _facade_specs CONFIGURE_DEPENDS "${_facade_root}/additions/*.json")
if(NOT _facade_specs)
  message(FATAL_ERROR "Missing compatibility declarations in ${_facade_root}")
endif()
set(_typed_facades --typed-additions ${_facade_specs})
if(INFINIOPS_ENABLE_LM_COMPAT)
  file(GLOB _members CONFIGURE_DEPENDS "${_facade_root}/public_members/*.inc")
  list(APPEND _typed_facades --public-members ${_members})
  list(APPEND _facade_specs ${_members}
    "${_facade_root}/runtime/capture_handle.h"
    "${_facade_root}/runtime/tuning.h"
    "${PROJECT_SOURCE_DIR}/legacy/src/selection_view.cc")
endif()
set(_facade_inputs ${_facade_specs}
  "${PROJECT_SOURCE_DIR}/legacy/tools/typed_additions.py"
  "${PROJECT_SOURCE_DIR}/legacy/include/infini/ops/compat/typed_route.h")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_facade_inputs})
list(APPEND _profile_lock_inputs ${_facade_inputs})
