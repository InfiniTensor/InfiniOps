# Migration declarations and registration are generated in the build tree.
# Native sources never bring their former dispatcher into this target.
function(infiniops_prepare_lm_compat)
  set(_package "${PROJECT_SOURCE_DIR}/providers/lm_native")
  set(_compat "${PROJECT_BINARY_DIR}/generated/compat/include")
  set(_registration "${PROJECT_BINARY_DIR}/generated/lm-native")
  set(_add_adapter "${PROJECT_BINARY_DIR}/generated/lm-add")
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/verify_native_inputs.py"
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/compatibility/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/verification/baseline/stack.lock.json"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Native/public migration input integrity verification failed")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/generate_compat.py"
    --source "${PROJECT_SOURCE_DIR}/compatibility/infiniops-1ca4777"
    --inventory "${PROJECT_SOURCE_DIR}/verification/baseline/lm-inventory.json"
    --provider-root "${_package}/src" --output "${_compat}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Fixed LM public compatibility generation failed")
  endif()
  include("${PROJECT_BINARY_DIR}/generated/compat/sources.cmake")
  set(INFINIOPS_LM_COMPAT_BRIDGE_SOURCES "${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES}" PARENT_SCOPE)
  set(_devices cpu)
  if(INFINIOPS_ENABLE_NVIDIA)
    list(APPEND _devices nvidia)
  endif()
  if(INFINIOPS_LM_BORROWED_ADD)
    set(_add_adapter_enabled ON)
  else()
    set(_add_adapter_enabled OFF)
  endif()
  # The original native files remain hash-locked and unmodified. A private,
  # reviewed execution adapter is derived only in the build directory. OFF
  # removes tool-owned derived headers and restores exactly the original slot.
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_add.py"
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/compatibility/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/verification/baseline/stack.lock.json"
    --recipe "${_package}/adapters/add/recipe.json" --output "${_add_adapter}"
    --devices ${_devices} --enabled "${_add_adapter_enabled}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned private Add execution adaptation failed")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/generate_native_registration.py"
    --manifest "${_package}/source-manifest.json"
    --output "${_registration}" --devices ${_devices}
    --add-adapter-audit "${_add_adapter}/add-execution-audit.json"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Direct native provider registration generation failed")
  endif()
  include("${_registration}/sources.cmake")
  set(INFINIOPS_LM_COMPAT_INCLUDE "${_compat}" PARENT_SCOPE)
  set(INFINIOPS_LM_REGISTRATION_SOURCES "${INFINIOPS_LM_REGISTRATION_SOURCES}" PARENT_SCOPE)
  set(INFINIOPS_LM_ADD_ADAPTER_DIR "${_add_adapter}" PARENT_SCOPE)
  file(GLOB_RECURSE _inputs CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/compatibility/infiniops-1ca4777/src/*"
    "${_package}/src/*" "${_package}/scripts/*" "${_package}/patches/*"
    "${_package}/cmake/*" "${_package}/LICENSES/*" "${_package}/adapters/*")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inputs}
    "${PROJECT_SOURCE_DIR}/tools/generate_compat.py"
    "${PROJECT_SOURCE_DIR}/tools/generate_native_registration.py"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_add.py"
    "${PROJECT_SOURCE_DIR}/tools/verify_native_inputs.py"
    "${PROJECT_SOURCE_DIR}/verification/baseline/stack.lock.json"
    "${PROJECT_SOURCE_DIR}/verification/baseline/lm-inventory.json"
    "${PROJECT_SOURCE_DIR}/compatibility/infiniops-1ca4777/public-inputs.json"
    "${_package}/source-manifest.json" "${_package}/THIRD_PARTY.txt")
endfunction()

function(infiniops_attach_lm_compat target)
  set(_package "${PROJECT_SOURCE_DIR}/providers/lm_native")
  target_sources(${target} PRIVATE ${INFINIOPS_LM_REGISTRATION_SOURCES} ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES})
  target_include_directories(${target} SYSTEM BEFORE PUBLIC
    $<BUILD_INTERFACE:${INFINIOPS_LM_COMPAT_INCLUDE}>)
  target_include_directories(${target} SYSTEM PRIVATE "${_package}/src"
    "${_package}" "${INFINIOPS_LM_ADD_ADAPTER_DIR}")
  target_compile_definitions(${target} PRIVATE WITH_CPU=1)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  if(INFINIOPS_ENABLE_NVIDIA)
    # Upstream generated Call/dispatch units use NVCC in this recipe, including
    # CPU implementations. Preserve that frontend for migrated bridge bodies.
    set_source_files_properties(${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES}
      PROPERTIES LANGUAGE CUDA)
    include("${PROJECT_SOURCE_DIR}/cmake/NvidiaProviders.cmake")
    infiniops_attach_nvidia(${target} "${_package}")
  endif()
  install(DIRECTORY "${INFINIOPS_LM_COMPAT_INCLUDE}/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
  install(DIRECTORY "${_package}/LICENSES/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
  # The audit is inspectable; private adapters are deliberately not SDK headers.
  install(FILES "${INFINIOPS_LM_ADD_ADAPTER_DIR}/add-execution-audit.json"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/InfiniOps/migration")
  install(FILES "${_package}/THIRD_PARTY.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps" RENAME Pinned-InfiniOps-THIRD_PARTY.txt)
  # generate_compat copies exactly the public helper closure. Installing the
  # private source tree here could overwrite its rewritten compatibility shims.
endfunction()
