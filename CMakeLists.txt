cmake_minimum_required(VERSION 3.18)
project(InfiniOps VERSION 0.1.0 LANGUAGES CXX)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(CTest)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
find_package(InfiniRT CONFIG REQUIRED)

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
set_target_properties(infiniops PROPERTIES OUTPUT_NAME infiniops)
if(NOT MSVC)
  target_compile_options(infiniops PRIVATE -Wall -Wextra -Wpedantic)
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
  add_executable(infiniops_runtime_tests tests/test_runtime.cc)
  target_link_libraries(infiniops_runtime_tests PRIVATE InfiniOps::infiniops)
  target_include_directories(infiniops_runtime_tests PRIVATE tests)
  file(READ "${_generated}/provider_count.txt" _provider_count)
  target_compile_definitions(infiniops_runtime_tests PRIVATE EXPECTED_PROVIDER_COUNT=${_provider_count})
  add_test(NAME runtime_contract_provider_legacy COMMAND infiniops_runtime_tests)
  add_test(NAME contract_codegen_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_codegen.py")
  add_test(NAME sdk_verification_boundaries COMMAND "${Python3_EXECUTABLE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_verify_sdk.py")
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
