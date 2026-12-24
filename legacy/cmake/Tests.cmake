# Keep the compatibility tests in the product directory scope so they use
# the generated bridges' source properties and existing executable paths.
if(INFINIOPS_ENABLE_INFINITENSOR_ATEN_HOOKS OR INFINIOPS_ENABLE_INFINITENSOR_GENERATED_ATEN
   OR INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
  add_executable(infiniops_infinitensor_aten_hooks legacy/infini_tensor/tests/test_aten_hooks.cc)
  target_link_libraries(infiniops_infinitensor_aten_hooks PRIVATE InfiniOps::infiniops)
  if(INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN_HOOKS)
    target_compile_definitions(infiniops_infinitensor_aten_hooks PRIVATE INFINIOPS_TEST_ASCEND_ATEN_HOOKS=1)
  endif()
  add_test(NAME infinitensor_aten_hooks COMMAND infiniops_infinitensor_aten_hooks)
endif()
if(INFINIOPS_ENABLE_INFINITENSOR_CPU_ATEN OR INFINIOPS_ENABLE_INFINITENSOR_CAMBRICON_ATEN)
  add_executable(infiniops_cpu_aten_avg_pool2d_config legacy/infini_tensor/tests/test_cpu_aten_avg_pool2d_config.cc)
  target_link_libraries(infiniops_cpu_aten_avg_pool2d_config PRIVATE InfiniOps::infiniops)
  add_test(NAME infinitensor_cpu_aten_avg_pool2d_config COMMAND infiniops_cpu_aten_avg_pool2d_config)
endif()
if(INFINIOPS_ENABLE_NVIDIA)
  add_executable(infiniops_copy_shared_metadata legacy/tests/test_copy_shared_metadata.cc)
  target_compile_features(infiniops_copy_shared_metadata PRIVATE cxx_std_17)
  target_include_directories(infiniops_copy_shared_metadata PRIVATE
      providers "${_fixed_source_view}/src")
  target_link_libraries(infiniops_copy_shared_metadata PRIVATE
    infiniops CUDA::cudart CUDA::cuda_driver)
  add_test(NAME copy_shared_metadata_nvidia COMMAND infiniops_copy_shared_metadata)
  set_tests_properties(copy_shared_metadata_nvidia PROPERTIES TIMEOUT 120)
endif()
add_executable(infiniops_legacy_single_prepare legacy/tests/test_legacy_single_prepare.cc)
target_compile_features(infiniops_legacy_single_prepare PRIVATE cxx_std_17)
target_include_directories(infiniops_legacy_single_prepare PRIVATE include "${_legacy_include}")
target_link_libraries(infiniops_legacy_single_prepare PRIVATE InfiniRT::infinirt Threads::Threads)
add_test(NAME legacy_single_prepare COMMAND infiniops_legacy_single_prepare)
if(EXISTS "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777/src/dispatcher.h")
  add_executable(infiniops_legacy_make_signatures legacy/tests/test_legacy_make_signatures.cc)
  target_compile_features(infiniops_legacy_make_signatures PRIVATE cxx_std_17)
  # This standalone protocol fixture tests the full frozen facade, including
  # in a minimal legacy build which does not generate its dispatcher header.
  target_include_directories(infiniops_legacy_make_signatures PRIVATE include "${_legacy_include}"
    "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777/src")
  target_link_libraries(infiniops_legacy_make_signatures PRIVATE InfiniRT::infinirt Threads::Threads)
  add_test(NAME legacy_make_signatures COMMAND infiniops_legacy_make_signatures)
endif()
if(NOT INFINIOPS_ENABLE_BUILTIN_CPU AND NOT INFINIOPS_ENABLE_INFINITENSOR_GENERATED_LEGACY)
  add_executable(infiniops_legacy_optional_cpu legacy/tests/test_optional_cpu.cc)
  target_link_libraries(infiniops_legacy_optional_cpu PRIVATE InfiniOps::infiniops)
  add_test(NAME legacy_optional_cpu COMMAND infiniops_legacy_optional_cpu)
endif()
if(INFINIOPS_ENABLE_LM_COMPAT)
  if(INFINIOPS_ENABLE_NVIDIA)
    if(INFINIOPS_LEGACY_ADDITIONS OR INFINIOPS_LM_PAGED_ATTENTION)
      add_executable(infiniops_legacy_additions legacy/tests/test_legacy_additions.cc)
      target_link_libraries(infiniops_legacy_additions PRIVATE InfiniOps::infiniops CUDA::cudart)
      if(NOT INFINIOPS_LEGACY_ADDITIONS)
        target_compile_definitions(infiniops_legacy_additions PRIVATE TEST_PAGED_ONLY)
      elseif(INFINIOPS_LM_EXTENDED_PROVIDERS)
        target_compile_definitions(infiniops_legacy_additions PRIVATE TEST_EXTENDED_CUDA)
      endif()
      if(INFINIOPS_LM_PAGED_ATTENTION)
        target_compile_definitions(infiniops_legacy_additions PRIVATE TEST_PAGED_WRITE)
      endif()
      add_test(NAME legacy_additions COMMAND infiniops_legacy_additions)
    endif()
    add_executable(infiniops_sequence_extensions legacy/tests/test_sequence_extensions.cc)
    target_link_libraries(infiniops_sequence_extensions PRIVATE InfiniOps::infiniops CUDA::cudart)
    add_test(NAME legacy_sequence_extensions COMMAND infiniops_sequence_extensions)
  endif()
  add_executable(infiniops_lm_native_cpu_tests legacy/tests/test_lm_native_cpu.cc)
  target_link_libraries(infiniops_lm_native_cpu_tests PRIVATE InfiniOps::infiniops)
  add_test(NAME lm_native_cpu_public_api COMMAND infiniops_lm_native_cpu_tests)
  add_executable(infiniops_lm_config_protocol_tests legacy/tests/test_lm_config_protocol.cc)
  target_link_libraries(infiniops_lm_config_protocol_tests PRIVATE InfiniOps::infiniops)
  add_test(NAME lm_config_protocol_cpu COMMAND infiniops_lm_config_protocol_tests cpu)
  add_executable(infiniops_lm_capability_domains legacy/tests/test_lm_capability_domains.cc)
  target_link_libraries(infiniops_lm_capability_domains PRIVATE InfiniOps::infiniops)
  add_test(NAME lm_capability_domains COMMAND infiniops_lm_capability_domains)
  if(INFINIOPS_ENABLE_NVIDIA)
    target_compile_definitions(infiniops_lm_config_protocol_tests PRIVATE INFINIOPS_TEST_CUDA=1)
    target_link_libraries(infiniops_lm_config_protocol_tests PRIVATE CUDA::cudart)
    add_test(NAME lm_config_protocol_nvidia COMMAND infiniops_lm_config_protocol_tests gpu)
  endif()
  set(_protocol_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _protocol_bridges INCLUDE REGEX "/compat_(copy|cast|fill|cat|add|gemm|topk_softmax|row_l2_normalize)\\.cc$")
  add_executable(infiniops_compat_protocol_tests legacy/tests/test_compat_runtime.cc src/runtime.cc
    ${_protocol_bridges})
  target_include_directories(infiniops_compat_protocol_tests PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include"
    include "${_legacy_include}" "${_fixed_source_view}/src")
  target_compile_definitions(infiniops_compat_protocol_tests PRIVATE INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_compat_protocol_tests PRIVATE cxx_std_17)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_compat_protocol_tests PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  target_link_libraries(infiniops_compat_protocol_tests PRIVATE InfiniRT::infinirt OpenMP::OpenMP_CXX)
  add_test(NAME lm_compatibility_protocol COMMAND infiniops_compat_protocol_tests)
  set(_binding_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _binding_bridges INCLUDE REGEX "/compat_(add|rms_norm)\\.cc$")
  add_executable(infiniops_legacy_binding_tests legacy/tests/test_legacy_execution_binding.cc
    src/runtime.cc ${_binding_bridges})
  target_include_directories(infiniops_legacy_binding_tests PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}")
  target_compile_definitions(infiniops_legacy_binding_tests PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_legacy_binding_tests PRIVATE cxx_std_17)
  target_link_libraries(infiniops_legacy_binding_tests PRIVATE InfiniRT::infinirt)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_legacy_binding_tests PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME legacy_prepared_execution_binding COMMAND infiniops_legacy_binding_tests)
  set(_canonical_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _canonical_bridges INCLUDE REGEX "/compat_rms_norm\\.cc$")
  add_executable(infiniops_canonical_native_views legacy/tests/test_canonical_native_views.cc
    src/runtime.cc ${_canonical_bridges})
  target_include_directories(infiniops_canonical_native_views PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}")
  target_compile_definitions(infiniops_canonical_native_views PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_canonical_native_views PRIVATE cxx_std_17)
  target_link_libraries(infiniops_canonical_native_views PRIVATE InfiniRT::infinirt)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_canonical_native_views PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME canonical_native_shared_views COMMAND infiniops_canonical_native_views)
  set(_configuration_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _configuration_bridges INCLUDE REGEX "/compat_(add|mul|row_l2_normalize|fill)\\.cc$")
  add_executable(infiniops_legacy_configuration_tests legacy/tests/test_legacy_configuration.cc
    src/runtime.cc ${_configuration_bridges})
  target_include_directories(infiniops_legacy_configuration_tests PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}"
    "${_fixed_source_view}/src")
  target_compile_definitions(infiniops_legacy_configuration_tests PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_legacy_configuration_tests PRIVATE cxx_std_17)
  target_link_libraries(infiniops_legacy_configuration_tests PRIVATE InfiniRT::infinirt)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_legacy_configuration_tests PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME legacy_configuration_ownership COMMAND infiniops_legacy_configuration_tests)
  set(_inplace_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _inplace_bridges INCLUDE REGEX "/compat_add\\.cc$")
  add_executable(infiniops_native_inplace_lifetime legacy/tests/test_native_inplace_lifetime.cc
    src/runtime.cc ${_inplace_bridges})
  target_include_directories(infiniops_native_inplace_lifetime PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}")
  target_compile_definitions(infiniops_native_inplace_lifetime PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_native_inplace_lifetime PRIVATE cxx_std_17)
  target_link_libraries(infiniops_native_inplace_lifetime PRIVATE InfiniRT::infinirt)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_native_inplace_lifetime PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME native_inplace_lifetime COMMAND infiniops_native_inplace_lifetime)
  add_executable(infiniops_legacy_object_only legacy/tests/test_legacy_object_only.cc
    src/runtime.cc ${_inplace_bridges})
  target_include_directories(infiniops_legacy_object_only PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}")
  target_compile_definitions(infiniops_legacy_object_only PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_legacy_object_only PRIVATE cxx_std_17)
  target_link_libraries(infiniops_legacy_object_only PRIVATE InfiniRT::infinirt)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_target_properties(infiniops_legacy_object_only PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME legacy_object_only_boundary COMMAND infiniops_legacy_object_only)
  set(_fused_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  list(FILTER _fused_bridges INCLUDE REGEX "/compat_rms_norm\\.cc$")
  add_executable(infiniops_legacy_fused_object legacy/tests/test_legacy_fused_object.cc
    src/runtime.cc ${_fused_bridges})
  target_include_directories(infiniops_legacy_fused_object PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}"
    "${_fixed_source_view}/src"
    "${_fixed_source_view}"
    "${INFINIOPS_LM_RMS_ADAPTER_DIR}")
  target_compile_definitions(infiniops_legacy_fused_object PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
  target_compile_features(infiniops_legacy_fused_object PRIVATE cxx_std_17)
  target_link_libraries(infiniops_legacy_fused_object PRIVATE
    InfiniRT::infinirt OpenMP::OpenMP_CXX Threads::Threads)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_source_files_properties(legacy/tests/test_legacy_fused_object.cc PROPERTIES LANGUAGE CUDA)
    set_target_properties(infiniops_legacy_fused_object PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME legacy_fused_object_boundary COMMAND infiniops_legacy_fused_object)
  add_executable(infiniops_prepared_rms_metadata legacy/tests/test_prepared_rms_metadata.cc
    src/runtime.cc ${_fused_bridges})
  target_include_directories(infiniops_prepared_rms_metadata PRIVATE
    "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include "${_legacy_include}"
    "${_fixed_source_view}/src"
    "${_fixed_source_view}"
    "${PROJECT_SOURCE_DIR}/legacy/lm/adapters"
    "${INFINIOPS_LM_RMS_ADAPTER_DIR}")
  target_compile_definitions(infiniops_prepared_rms_metadata PRIVATE
    INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1
    INFINIOPS_TEST_RMS_BORROWED=$<BOOL:${INFINIOPS_LM_BORROWED_RMS}>
    INFINIOPS_TEST_RMS_PREPARED=$<AND:$<BOOL:${INFINIOPS_LM_BORROWED_RMS}>,$<BOOL:${INFINIOPS_LM_RMS_PREPARED_METADATA}>>
    INFINIOPS_TEST_RMS_FUSED=$<BOOL:${INFINIOPS_LM_FUSED_RMS}>)
  target_compile_features(infiniops_prepared_rms_metadata PRIVATE cxx_std_17)
  target_link_libraries(infiniops_prepared_rms_metadata PRIVATE InfiniRT::infinirt OpenMP::OpenMP_CXX)
  if(INFINIOPS_ENABLE_NVIDIA)
    set_source_files_properties(legacy/tests/test_prepared_rms_metadata.cc PROPERTIES LANGUAGE CUDA)
    set_target_properties(infiniops_prepared_rms_metadata PROPERTIES
      CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  endif()
  add_test(NAME prepared_rms_metadata_boundary COMMAND infiniops_prepared_rms_metadata)
  add_executable(infiniops_native_execute_tests legacy/tests/test_native_execute.cc)
  target_link_libraries(infiniops_native_execute_tests PRIVATE InfiniOps::infiniops)
  add_test(NAME pinned_native_execution_overloads COMMAND infiniops_native_execute_tests)
endif()
# Standalone Tensor distributions can retain the old public declarations
# without shipping the frozen LM profile or its complete provider sources.
if(NOT INFINIOPS_ENABLE_LM_COMPAT)
  foreach(_module profiles/infini_lm legacy/lm/mappings providers/nvidia providers/common/cuda_style
                  providers/cpu/native legacy/frozen/infiniops-1ca4777)
    if(NOT IS_DIRECTORY "${PROJECT_SOURCE_DIR}/${_module}")
      message(STATUS "Skipping fixed LM tests in trimmed source tree (absent: ${_module})")
      return()
    endif()
  endforeach()
endif()
add_test(NAME private_copy_adaptation_boundaries COMMAND "${Python3_EXECUTABLE}"
  -B "${PROJECT_SOURCE_DIR}/legacy/tests/test_native_copy_adapter.py")
add_test(NAME compatibility_codegen_boundaries COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/legacy/tests/test_compat_codegen.py")
if(EXISTS "${PROJECT_SOURCE_DIR}/legacy/tuning/project.py")
  add_test(NAME legacy_tuning_projection COMMAND "${Python3_EXECUTABLE}" -B
    "${PROJECT_SOURCE_DIR}/legacy/tests/test_tuning_projection.py")
endif()
add_test(NAME legacy_fused_registration_boundaries COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/legacy/tests/test_legacy_fused_registration.py")
add_test(NAME private_add_adaptation_boundaries COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/legacy/tests/test_native_add_adapter.py")
add_test(NAME private_rms_adaptation_boundaries COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/legacy/tests/test_native_rms_adapter.py")
if(INFINIOPS_ENABLE_NVIDIA)
  file(GLOB _lm_gpu_tests CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/legacy/tests/test_lm_native_*.cc")
  list(FILTER _lm_gpu_tests EXCLUDE REGEX "_cpu\\.cc$")
  foreach(_source IN LISTS _lm_gpu_tests)
    get_filename_component(_name "${_source}" NAME_WE)
    add_executable(infiniops_${_name} "${_source}")
    target_link_libraries(infiniops_${_name} PRIVATE InfiniOps::infiniops CUDA::cudart)
    add_test(NAME ${_name} COMMAND infiniops_${_name})
  endforeach()
  add_executable(infiniops_lm_instance_protocol_tests legacy/tests/test_lm_instance_protocol.cc)
  target_link_libraries(infiniops_lm_instance_protocol_tests PRIVATE
    InfiniOps::infiniops CUDA::cudart)
  add_test(NAME lm_instance_protocol COMMAND infiniops_lm_instance_protocol_tests)
endif()
add_test(NAME native_migration_boundaries COMMAND "${Python3_EXECUTABLE}"
  "${PROJECT_SOURCE_DIR}/legacy/tests/test_native_migration.py")
