cmake_minimum_required(VERSION 3.18)
project(InfiniOps VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(InfiniRT CONFIG REQUIRED)
option(INFINIOPS_ENABLE_LM_COMPAT "Build the fixed InfiniLM compatibility and native provider package" OFF)
option(INFINIOPS_ENABLE_NVIDIA "Enable the complete fixed LM NVIDIA provider recipe" OFF)
option(INFINIOPS_LM_BORROWED_ADD "Use the pinned private Add execution adapter (OFF restores the original concrete type)" ON)
configure_file(cmake/BuildConfig.h.in
  "${PROJECT_BINARY_DIR}/generated/include/infini/ops/build_config.h" @ONLY)
if(INFINIOPS_ENABLE_NVIDIA AND NOT INFINIOPS_ENABLE_LM_COMPAT)
  message(FATAL_ERROR "NVIDIA migration requires INFINIOPS_ENABLE_LM_COMPAT")
endif()
if(INFINIOPS_ENABLE_NVIDIA)
  # Language initialization must occur at directory scope: CMake's CUDA rule
  # variables are otherwise lost when a helper function returns.
  enable_language(CUDA)
  find_package(CUDAToolkit 12.3 REQUIRED)
endif()
if(INFINIOPS_ENABLE_LM_COMPAT)
  include(cmake/LmCompatibility.cmake)
  infiniops_prepare_lm_compat()
endif()

include(cmake/DiscoverPackages.cmake)
set(INFINIOPS_RT_REVISION "cd1d48258f0a6b8d9f66111d5d6cb1664205e78d")
set(_generated "${CMAKE_CURRENT_BINARY_DIR}/generated")
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_contracts.py"
  --contract ${_contract_files} --output "${_generated}/include/infini/ops/contracts"
  --catalog-source "${_generated}/catalog.cc" --defaults ${_default_files}
  RESULT_VARIABLE _generation_result)
if(NOT _generation_result EQUAL 0)
  message(FATAL_ERROR "Public contract generation failed")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_contracts.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/assemble_providers.py"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_suites.py")
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/assemble_providers.py"
  --output "${_generated}/provider_assembly.cc"
  --count-output "${_generated}/provider_count.txt" ${_provider_sources}
  RESULT_VARIABLE _assembly_result)
if(NOT _assembly_result EQUAL 0)
  message(FATAL_ERROR "Provider assembly failed")
endif()
execute_process(COMMAND "${Python3_EXECUTABLE}"
  "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_suites.py"
  --contracts ${_contract_files} --suites ${_suite_files}
  --output "${_generated}/shared_suites.cc"
  --suite-output-dir "${_generated}/suites"
  RESULT_VARIABLE _suite_result)
if(NOT _suite_result EQUAL 0)
  message(FATAL_ERROR "Every public contract needs a valid nonempty shared suite")
endif()

add_library(infiniops SHARED src/runtime.cc src/registry.cc src/legacy.cc
  "${_generated}/provider_assembly.cc" "${_generated}/catalog.cc" ${_provider_sources})
add_library(InfiniOps::infiniops ALIAS infiniops)
target_compile_features(infiniops PUBLIC cxx_std_17)
target_compile_definitions(infiniops PRIVATE INFINIOPS_BUILDING_LIBRARY=1)
target_include_directories(infiniops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${_generated}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)
target_link_libraries(infiniops PUBLIC InfiniRT::infinirt)
if(INFINIOPS_ENABLE_LM_COMPAT)
  infiniops_attach_lm_compat(infiniops)
endif()
set_target_properties(infiniops PROPERTIES OUTPUT_NAME infiniops)
if(NOT MSVC)
  target_compile_options(infiniops PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
endif()

add_library(provider_sdk INTERFACE)
add_library(InfiniOps::ProviderSDK ALIAS provider_sdk)
set_target_properties(provider_sdk PROPERTIES EXPORT_NAME ProviderSDK)
target_link_libraries(provider_sdk INTERFACE infiniops)

install(TARGETS infiniops provider_sdk EXPORT InfiniOpsTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${_generated}/include/" DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY "${_generated}/include/infini/ops/contracts/"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/contracts
  FILES_MATCHING PATTERN "*.contract.json")
install(FILES tests/add_suite.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/infini/ops/testing)
install(DIRECTORY "${_generated}/suites/" DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/suites)
install(FILES LICENSE THIRD_PARTY.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps)
install(FILES tools/generate_contracts.py tools/assemble_providers.py tools/generate_suites.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools)
set(_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/InfiniOps")
configure_package_config_file(cmake/InfiniOpsConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfig.cmake"
  INSTALL_DESTINATION "${_package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(EXPORT InfiniOpsTargets NAMESPACE InfiniOps:: DESTINATION "${_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfigVersion.cmake"
  DESTINATION "${_package_dir}")

if(BUILD_TESTING)
  if(INFINIOPS_ENABLE_LM_COMPAT)
    add_executable(infiniops_lm_native_cpu_tests tests/test_lm_native_cpu.cc)
    target_link_libraries(infiniops_lm_native_cpu_tests PRIVATE InfiniOps::infiniops)
    add_test(NAME lm_native_cpu_public_api COMMAND infiniops_lm_native_cpu_tests)
    add_executable(infiniops_add_public_matrix tests/test_add_public_matrix.cc)
    target_link_libraries(infiniops_add_public_matrix PRIVATE InfiniOps::infiniops)
    if(INFINIOPS_ENABLE_NVIDIA)
      target_compile_definitions(infiniops_add_public_matrix PRIVATE INFINIOPS_TEST_CUDA=1)
      target_link_libraries(infiniops_add_public_matrix PRIVATE CUDA::cudart)
      add_test(NAME add_public_matrix_nvidia COMMAND infiniops_add_public_matrix gpu)
    endif()
    add_test(NAME add_public_matrix_cpu COMMAND infiniops_add_public_matrix cpu)
    add_executable(infiniops_lm_config_protocol_tests tests/test_lm_config_protocol.cc)
    target_link_libraries(infiniops_lm_config_protocol_tests PRIVATE InfiniOps::infiniops)
    add_test(NAME lm_config_protocol_cpu COMMAND infiniops_lm_config_protocol_tests cpu)
    add_executable(infiniops_lm_capability_domains tests/test_lm_capability_domains.cc)
    target_link_libraries(infiniops_lm_capability_domains PRIVATE InfiniOps::infiniops)
    add_test(NAME lm_capability_domains COMMAND infiniops_lm_capability_domains)
    if(INFINIOPS_ENABLE_NVIDIA)
      target_compile_definitions(infiniops_lm_config_protocol_tests PRIVATE INFINIOPS_TEST_CUDA=1)
      target_link_libraries(infiniops_lm_config_protocol_tests PRIVATE CUDA::cudart)
      add_test(NAME lm_config_protocol_nvidia COMMAND infiniops_lm_config_protocol_tests gpu)
    endif()
    set(_protocol_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
    list(FILTER _protocol_bridges INCLUDE REGEX "/compat_(copy|cast|fill|cat|add|gemm|topk_softmax|row_l2_normalize)\\.cc$")
    add_executable(infiniops_compat_protocol_tests tests/test_compat_runtime.cc src/runtime.cc
      ${_protocol_bridges})
    target_include_directories(infiniops_compat_protocol_tests PRIVATE
      "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include"
      include "${PROJECT_SOURCE_DIR}/providers/lm_native/src")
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
    add_executable(infiniops_legacy_binding_tests tests/test_legacy_execution_binding.cc
      src/runtime.cc ${_binding_bridges})
    target_include_directories(infiniops_legacy_binding_tests PRIVATE
      "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include)
    target_compile_definitions(infiniops_legacy_binding_tests PRIVATE
      INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
    target_compile_features(infiniops_legacy_binding_tests PRIVATE cxx_std_17)
    target_link_libraries(infiniops_legacy_binding_tests PRIVATE InfiniRT::infinirt)
    if(INFINIOPS_ENABLE_NVIDIA)
      set_target_properties(infiniops_legacy_binding_tests PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    endif()
    add_test(NAME legacy_prepared_execution_binding COMMAND infiniops_legacy_binding_tests)
    set(_configuration_bridges ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
    list(FILTER _configuration_bridges INCLUDE REGEX "/compat_(add|mul|row_l2_normalize|fill)\\.cc$")
    add_executable(infiniops_legacy_configuration_tests tests/test_legacy_configuration.cc
      src/runtime.cc ${_configuration_bridges})
    target_include_directories(infiniops_legacy_configuration_tests PRIVATE
      "${INFINIOPS_LM_COMPAT_INCLUDE}" "${PROJECT_BINARY_DIR}/generated/include" include)
    target_compile_definitions(infiniops_legacy_configuration_tests PRIVATE
      INFINIOPS_BUILDING_LIBRARY=1 WITH_CPU=1)
    target_compile_features(infiniops_legacy_configuration_tests PRIVATE cxx_std_17)
    target_link_libraries(infiniops_legacy_configuration_tests PRIVATE InfiniRT::infinirt)
    if(INFINIOPS_ENABLE_NVIDIA)
      set_target_properties(infiniops_legacy_configuration_tests PROPERTIES
        CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
    endif()
    add_test(NAME legacy_configuration_ownership COMMAND infiniops_legacy_configuration_tests)
    add_executable(infiniops_native_execute_tests tests/test_native_execute.cc)
    target_link_libraries(infiniops_native_execute_tests PRIVATE InfiniOps::infiniops)
    add_test(NAME pinned_native_execution_overloads COMMAND infiniops_native_execute_tests)
  else()
  add_executable(infiniops_runtime_tests tests/test_runtime.cc)
  target_link_libraries(infiniops_runtime_tests PRIVATE InfiniOps::infiniops)
  target_include_directories(infiniops_runtime_tests PRIVATE tests)
  file(READ "${_generated}/provider_count.txt" _provider_count)
  target_compile_definitions(infiniops_runtime_tests PRIVATE EXPECTED_PROVIDER_COUNT=${_provider_count})
  add_test(NAME runtime_contract_provider_legacy COMMAND infiniops_runtime_tests)
  endif()
  add_test(NAME contract_codegen_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_codegen.py")
  add_test(NAME compatibility_codegen_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compat_codegen.py")
  add_test(NAME native_migration_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_native_migration.py")
  add_test(NAME private_add_adaptation_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_native_add_adapter.py")
  add_test(NAME sdk_verification_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_sdk.py")
  if(INFINIOPS_ENABLE_NVIDIA)
    file(GLOB _lm_gpu_tests CONFIGURE_DEPENDS "${PROJECT_SOURCE_DIR}/tests/test_lm_native_*.cc")
    list(FILTER _lm_gpu_tests EXCLUDE REGEX "_cpu\\.cc$")
    foreach(_source IN LISTS _lm_gpu_tests)
      get_filename_component(_name "${_source}" NAME_WE)
      add_executable(infiniops_${_name} "${_source}")
      target_link_libraries(infiniops_${_name} PRIVATE InfiniOps::infiniops CUDA::cudart)
      add_test(NAME ${_name} COMMAND infiniops_${_name})
    endforeach()
    add_executable(infiniops_lm_instance_protocol_tests tests/test_lm_instance_protocol.cc)
    target_link_libraries(infiniops_lm_instance_protocol_tests PRIVATE
      InfiniOps::infiniops CUDA::cudart)
    add_test(NAME lm_instance_protocol COMMAND infiniops_lm_instance_protocol_tests)
  endif()
  add_executable(infiniops_shared_suites "${_generated}/shared_suites.cc")
  target_link_libraries(infiniops_shared_suites PRIVATE InfiniOps::infiniops)
  add_test(NAME public_shared_suites COMMAND infiniops_shared_suites)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/verification/tests")
    add_test(NAME verification_unit_tests COMMAND "${Python3_EXECUTABLE}" -B
      -m unittest discover -s tests)
    set_tests_properties(verification_unit_tests PROPERTIES
      WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/verification")
  endif()
endif()
