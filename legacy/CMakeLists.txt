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
endif()
if(INFINIOPS_ENABLE_INFINITENSOR_ATEN_HOOKS OR INFINIOPS_ENABLE_INFINITENSOR_GENERATED_ATEN
   OR INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
  add_subdirectory(infini_tensor)
endif()
