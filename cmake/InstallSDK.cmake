# Install the public product and its source-provider SDK.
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
install(DIRECTORY "${_generated}/suites/" DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/suites)
install(FILES LICENSE THIRD_PARTY.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps)
install(FILES tools/generate_contracts.py tools/assemble_providers.py tools/generate_suites.py
  tools/device_catalog.py tools/device_catalog.json tools/runner_codegen.py
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools)
install(DIRECTORY testing/ DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/testing)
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
install(EXPORT InfiniOpsTargets NAMESPACE InfiniOps:: DESTINATION "${_package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfig.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/InfiniOpsConfigVersion.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ProviderPackages.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ProviderLinkInputs.cmake"
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/VerifyProviderLink.cmake"
  DESTINATION "${_package_dir}")

