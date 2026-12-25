if(NOT INFINIOPS_ENABLE_LM_COMPAT AND NOT INFINIOPS_ENABLE_INFINITENSOR_GENERATED_LEGACY)
  target_sources(infiniops PRIVATE src/legacy.cc)
endif()
target_include_directories(infiniops_build_settings INTERFACE
  "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_include_directories(infiniops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
infiniops_install_headers("${CMAKE_CURRENT_SOURCE_DIR}/include")
if(INFINIOPS_ENABLE_LM_COMPAT AND INFINIOPS_LEGACY_ADDITIONS)
  target_sources(infiniops PRIVATE src/selection_view.cc)
  target_include_directories(infiniops PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/lm/runtime>)
  infiniops_install_headers("${CMAKE_CURRENT_SOURCE_DIR}/lm/runtime")
  if(INFINIOPS_ENABLE_TUNING)
    target_compile_definitions(infiniops PRIVATE INFINIOPS_WITH_SELECTION)
  endif()
endif()
if(INFINIOPS_ENABLE_TUNING)
  add_subdirectory(tuning)
  if(_legacy_projection_catalog AND _selection_specs)
    # Slot defaults are product inputs and are not encoded in the catalog.
    set(_profile_tuning_inputs ${_profile_tuning_inputs} "${_legacy_projection_catalog}"
      "${CMAKE_CURRENT_SOURCE_DIR}/tuning/project.py" "${CMAKE_CURRENT_SOURCE_DIR}/tuning/profile.h"
      "${CMAKE_CURRENT_SOURCE_DIR}/include/infini/ops/compat/provider.h" PARENT_SCOPE)
  endif()
endif()
if(INFINIOPS_ENABLE_INFINITENSOR_ATEN_HOOKS OR INFINIOPS_ENABLE_INFINITENSOR_GENERATED_ATEN
   OR INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
  add_subdirectory(infini_tensor)
endif()

option(INFINIOPS_ENABLE_TRAIN_COMPAT "Expose the NVIDIA training Add and accumulating Gemm calls" OFF)
if(INFINIOPS_ENABLE_TRAIN_COMPAT)
  if(INFINIOPS_ENABLE_LM_COMPAT OR INFINIOPS_ENABLE_INFINITENSOR_GENERATED_LEGACY
     OR NOT InfiniRT_WITH_NVIDIA)
    message(FATAL_ERROR "Select the independent NVIDIA training profile for Train compatibility")
  endif()
  target_compile_definitions(infiniops PRIVATE INFINIOPS_TRAIN_ADAPTER=1)
  target_include_directories(infiniops PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/infini_train/include>)
  infiniops_install_headers("${CMAKE_CURRENT_SOURCE_DIR}/infini_train/include")
endif()
