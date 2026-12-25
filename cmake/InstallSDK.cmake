# Install the public product and its source-provider SDK.
option(INFINIOPS_INSTALL_TESTING "Ship shared cases, test generators and executor SDK" ON)
add_library(provider_sdk INTERFACE)
add_library(InfiniOps::ProviderSDK ALIAS provider_sdk)
set_target_properties(provider_sdk PROPERTIES EXPORT_NAME ProviderSDK)
target_link_libraries(provider_sdk INTERFACE infiniops)

# Export the package target's actual CMake setting. A consumer can use a
# different compiler or architecture. Custom toolchains supply their own
# image manifests and must not inherit the host's CUDA settings.
foreach(_target IN LISTS _provider_package_targets)
  get_property(_cuda TARGET "${_target}" PROPERTY INFINIOPS_USES_CMAKE_CUDA)
  if(_cuda)
    get_property(_name TARGET "${_target}" PROPERTY INFINIOPS_PACKAGE_ID)
    get_property(_archs TARGET "${_target}" PROPERTY CUDA_ARCHITECTURES)
    if(_archs AND NOT _archs MATCHES "\\$<")
      set(_property "INFINIOPS_PACKAGE_${_name}_CUDA_ARCHITECTURES")
      set_property(TARGET provider_sdk PROPERTY "${_property}" "${_archs}")
      set_property(TARGET provider_sdk APPEND PROPERTY EXPORT_PROPERTIES "${_property}")
    endif()
  endif()
endforeach()

install(TARGETS infiniops provider_sdk EXPORT InfiniOpsTargets
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${_generated}/contract-index.json" "${_generated}/providers.sha256"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps)
foreach(_header IN LISTS _public_package_headers)
  get_filename_component(_subdir "${_header}" DIRECTORY)
  install(FILES "${_public_include}/${_header}" DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/${_subdir}")
endforeach()
infiniops_install_headers("${CMAKE_CURRENT_SOURCE_DIR}/include")
infiniops_install_headers("${_generated}/include")
install(DIRECTORY "${_generated}/include/infini/ops/contracts/"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/contracts
  FILES_MATCHING PATTERN "*.contract.json")
if(INFINIOPS_ENABLE_SUITES AND INFINIOPS_INSTALL_TESTING)
  install(DIRECTORY "${_generated}/tensor_cases/" DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tensor_cases)
  install(DIRECTORY "${_generated}/suites/" DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/suites)
endif()
install(FILES LICENSE THIRD_PARTY.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps)
install(FILES tools/generate_contracts.py tools/assemble_providers.py
  tools/device_catalog.py tools/device_catalog.json
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools)
if(INFINIOPS_INSTALL_TESTING)
  install(FILES tools/generate_suites.py tools/runner_codegen.py tools/dtype_variants.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools)
  install(DIRECTORY testing/ DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/testing)
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/generate_tuning_codec.py")
  install(FILES tools/generate_tuning_codec.py
    DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools)
endif()
set(_package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/InfiniOps")
configure_package_config_file(cmake/InfiniOpsConfig.cmake.in
  "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfig.cmake"
  INSTALL_DESTINATION "${_package_dir}"
  PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_DATADIR)
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfigVersion.cmake"
  VERSION ${PROJECT_VERSION} COMPATIBILITY SameMajorVersion)
install(FILES cmake/platforms/RuntimeFamilies.cmake DESTINATION "${_package_dir}/platforms")
install(EXPORT InfiniOpsTargets NAMESPACE InfiniOps:: DESTINATION "${_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfigVersion.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ProviderPackages.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ProviderLeaves.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/LocalProviders.h.in"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ProviderLinkInputs.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyProviderLink.cmake"
  DESTINATION "${_package_dir}")

