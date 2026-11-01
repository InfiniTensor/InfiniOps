# Source packages use contracts/, providers/, and suites/ (or tests/suites/).
# package.json is optional; unique-provider defaults need no package policy.
# This subset deliberately does not claim arbitrary vendor/DSL toolchain support.
set(INFINIOPS_PACKAGE_PATHS "" CACHE STRING "External contract/provider/suite package roots")
set(INFINIOPS_PROVIDER_PATHS "" CACHE STRING "Additional source-only provider directories")
set(_contract_files)
set(_provider_sources)
set(_suite_files)
set(_default_files)
set(_package_roots "${CMAKE_CURRENT_SOURCE_DIR}" ${INFINIOPS_PACKAGE_PATHS})
foreach(_root IN LISTS _package_roots)
  if(NOT IS_DIRECTORY "${_root}")
    message(FATAL_ERROR "Package directory does not exist: ${_root}")
  endif()
  file(GLOB_RECURSE _contracts CONFIGURE_DEPENDS "${_root}/contracts/*.json")
  file(GLOB_RECURSE _providers CONFIGURE_DEPENDS
    "${_root}/providers/*.cc" "${_root}/providers/*.cpp" "${_root}/providers/*.cxx")
  # The pinned migration package has platform/toolchain-specific targets.
  # Its helpers must not be compiled by the generic C++ source-package path.
  list(FILTER _providers EXCLUDE REGEX "/providers/lm_native/")
  file(GLOB_RECURSE _suites CONFIGURE_DEPENDS
    "${_root}/suites/*.json" "${_root}/tests/suites/*.json")
  file(GLOB _defaults CONFIGURE_DEPENDS "${_root}/package.json")
  list(APPEND _contract_files ${_contracts})
  list(APPEND _provider_sources ${_providers})
  list(APPEND _suite_files ${_suites})
  list(APPEND _default_files ${_defaults})
endforeach()
foreach(_root IN LISTS INFINIOPS_PROVIDER_PATHS)
  if(NOT IS_DIRECTORY "${_root}")
    message(FATAL_ERROR "Provider directory does not exist: ${_root}")
  endif()
  file(GLOB_RECURSE _external_sources CONFIGURE_DEPENDS
    "${_root}/*.cc" "${_root}/*.cpp" "${_root}/*.cxx")
  if(NOT _external_sources)
    message(FATAL_ERROR "Provider directory contains no C++ sources: ${_root}")
  endif()
  list(APPEND _provider_sources ${_external_sources})
endforeach()
if(NOT _contract_files OR NOT _provider_sources)
  message(FATAL_ERROR "The selected source packages need contracts and providers")
endif()
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_contract_files} ${_provider_sources} ${_suite_files} ${_default_files})
