function(infiniops_replace_legacy_registration original adapter)
  list(FIND INFINIOPS_LM_REGISTRATION_SOURCES "${original}" _position)
  if(_position EQUAL -1)
    message(FATAL_ERROR "Cannot replace missing fixed registration: ${original}")
  endif()
  list(REMOVE_AT INFINIOPS_LM_REGISTRATION_SOURCES ${_position})
  list(INSERT INFINIOPS_LM_REGISTRATION_SOURCES ${_position} "${adapter}")
  set(INFINIOPS_LM_REGISTRATION_SOURCES "${INFINIOPS_LM_REGISTRATION_SOURCES}" PARENT_SCOPE)
endfunction()

function(infiniops_apply_lm_direct_registrations registration)
  foreach(_route IN LISTS _lm_direct_routes)
    foreach(_entry IN LISTS _lm_direct_adapter_${_route})
      set(_operator "${_entry}")
      set(_slot 0)
      if(_entry MATCHES "^([a-z0-9_]+)@([0-9]+)$")
        set(_operator "${CMAKE_MATCH_1}")
        set(_slot "${CMAKE_MATCH_2}")
      endif()
      if(_route MATCHES "^CPU_")
        set(_device cpu)
        set(_adapter "${PROJECT_SOURCE_DIR}/legacy/providers/cpu/${_operator}.cc")
        # CPU declarations use the NVCC frontend in the NVIDIA recipe.
        set(_extension cc)
        if(INFINIOPS_ENABLE_NVIDIA)
          set_source_files_properties("${_adapter}" PROPERTIES LANGUAGE CUDA)
          set(_extension cu)
        endif()
      else()
        set(_device nvidia)
        set(_extension cu)
        set(_adapter "${PROJECT_SOURCE_DIR}/legacy/providers/nvidia/${_operator}.cu")
      endif()
      infiniops_replace_legacy_registration(
        "${registration}/register_lm_native_${_device}_${_operator}_${_slot}.${_extension}" "${_adapter}")

      if(_route MATCHES "^(CPU|NVIDIA)_RMS_NORM$")
        set_source_files_properties("${_adapter}" PROPERTIES
          COMPILE_DEFINITIONS "INFINIOPS_${_route}_FUSED=$<BOOL:${INFINIOPS_LM_FUSED_RMS}>")
      elseif(_route STREQUAL "NVIDIA_COPY")
        set_source_files_properties("${_adapter}" PROPERTIES
          INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/providers"
          COMPILE_DEFINITIONS
          "INFINIOPS_NVIDIA_COPY_FUSED_GRAPH=$<BOOL:${INFINIOPS_LM_FUSED_GRAPH_OBJECTS}>;INFINIOPS_NVIDIA_COPY_SHARED_METADATA=$<BOOL:${INFINIOPS_LM_SHARED_COPY_METADATA}>")
      elseif(INFINIOPS_LM_FUSED_GRAPH_OBJECTS)
        if(_operator STREQUAL "flash_attn_with_kvcache")
          set_source_files_properties("${_adapter}" PROPERTIES
            COMPILE_DEFINITIONS INFINIOPS_LEGACY_NVIDIA_KV_ATTENTION_FUSED=1)
        elseif(_route STREQUAL "NVIDIA_SILU")
          set_source_files_properties("${_adapter}" PROPERTIES
            COMPILE_DEFINITIONS INFINIOPS_LEGACY_NVIDIA_SILU_FUSED=1)
        elseif(_route MATCHES "^NVIDIA_(GEMM|ROTARY|EMBEDDING|FUSED_ADD_RMS_NORM)$")
          set_source_files_properties("${_adapter}" PROPERTIES
            COMPILE_DEFINITIONS INFINIOPS_${_route}_FUSED_GRAPH=1)
        endif()
      endif()
    endforeach()
  endforeach()
  set(INFINIOPS_LM_REGISTRATION_SOURCES "${INFINIOPS_LM_REGISTRATION_SOURCES}" PARENT_SCOPE)
endfunction()

# Migration declarations and registration are generated in the build tree.
# Native sources never bring their former dispatcher into this target.
function(infiniops_prepare_lm_compat)
  set(_package "${PROJECT_SOURCE_DIR}/providers/lm_native")
  set(_compatibility_root "${PROJECT_SOURCE_DIR}/legacy/lm")
  set(_compat "${PROJECT_BINARY_DIR}/generated/compat/include")
  set(_registration "${PROJECT_BINARY_DIR}/generated/lm-native")
  set(_add_adapter "${PROJECT_BINARY_DIR}/generated/lm-add")
  set(_rms_adapter "${PROJECT_BINARY_DIR}/generated/lm-rms")
  set(_copy_adapter "${PROJECT_BINARY_DIR}/generated/lm-copy")
  set(_compat_generator "${PROJECT_SOURCE_DIR}/legacy/tools/generate_compat.py")
  set(_dispatch_profile "${PROJECT_SOURCE_DIR}/legacy/lm/legacy-dispatch.json")
  file(GLOB_RECURSE _compatibility_maps CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/legacy/lm/mappings/*.json")
  if(NOT _compatibility_maps OR NOT EXISTS "${_dispatch_profile}")
    message(FATAL_ERROR "Fixed LM requires the legacy signature mappings and dispatch profile")
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/verify_native_inputs.py"
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Native/public migration input integrity verification failed")
  endif()
  set(_compat_response "${PROJECT_BINARY_DIR}/generated/lm-compat.rsp")
  _infiniops_write_generator_response("${_compat_response}"
    --source "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777"
    --inventory "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/lm-inventory.json"
    --provider-root "${_package}/src" --output "${_compat}"
    --contract-catalog ${_contract_files} --compatibility-map ${_compatibility_maps})
  execute_process(COMMAND "${Python3_EXECUTABLE}" -X utf8
    "${_compat_generator}" "@${_compat_response}"
    RESULT_VARIABLE _result)
  if(NOT _result STREQUAL "0")
    message(FATAL_ERROR "Fixed LM public compatibility generation failed: ${_result}")
  endif()
  include("${PROJECT_BINARY_DIR}/generated/compat/sources.cmake")
  set(_dispatch_generator "${PROJECT_SOURCE_DIR}/legacy/tools/generate_dispatch_compat.py")
  set(_dispatch_source "${PROJECT_BINARY_DIR}/generated/compat/src/legacy_dispatch.cc")
  execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_dispatch_generator}"
    --catalog "${_compat}/compat-catalog.json" --profile "${_dispatch_profile}"
    --header "${_compat}/infini/ops/compat/generated_dispatch.h"
    --source "${_dispatch_source}" RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Legacy dispatch ABI generation failed")
  endif()
  set(INFINIOPS_LM_DISPATCH_SOURCE "${_dispatch_source}" PARENT_SCOPE)
  # Canonical-to-native eligibility belongs to the legacy compatibility package.
  # Source properties also reach standalone bridge mechanism test targets.
  set_source_files_properties(${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES} PROPERTIES
    INCLUDE_DIRECTORIES "${_compatibility_root}/adapters;${PROJECT_SOURCE_DIR}/providers/common")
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
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json"
    --recipe "${_compatibility_root}/adapters/add/recipe.json" --output "${_add_adapter}"
    --devices ${_devices} --enabled "${_add_adapter_enabled}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned private Add execution adaptation failed")
  endif()
  if(INFINIOPS_LM_BORROWED_RMS)
    set(_rms_adapter_enabled ON)
  else()
    set(_rms_adapter_enabled OFF)
  endif()
  if(INFINIOPS_LM_RMS_PREPARED_METADATA)
    set(_rms_prepared_metadata ON)
  else()
    set(_rms_prepared_metadata OFF)
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_rms.py"
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json"
    --recipe "${_compatibility_root}/adapters/rms_norm/recipe.json" --output "${_rms_adapter}"
    --devices ${_devices} --enabled "${_rms_adapter_enabled}"
    --prepared-metadata "${_rms_prepared_metadata}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned private RMSNorm execution adaptation failed")
  endif()
  if(INFINIOPS_LM_FUSED_RMS)
    set(_fused_rms_enabled ON)
  else()
    set(_fused_rms_enabled OFF)
  endif()
  if(INFINIOPS_LM_SHARED_COPY_METADATA)
    set(_shared_copy_enabled ON)
  else()
    set(_shared_copy_enabled OFF)
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_copy.py"
    --native "${_package}" --declarations "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777"
    --lock "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json"
    --recipe "${_compatibility_root}/adapters/copy/recipe.json" --output "${_copy_adapter}"
    --devices ${_devices} --enabled "${_shared_copy_enabled}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Pinned NVIDIA Copy preparation adaptation failed")
  endif()
  if(INFINIOPS_LM_FUSED_GRAPH_OBJECTS)
    set(_fused_graph_enabled ON)
  else()
    set(_fused_graph_enabled OFF)
  endif()
  execute_process(COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/legacy/tools/generate_native_registration.py"
    --manifest "${_package}/source-manifest.json"
    --compatibility-root "${_compatibility_root}"
    --output "${_registration}" --devices ${_devices}
    --add-adapter-audit "${_add_adapter}/add-execution-audit.json"
    --rms-adapter-audit "${_rms_adapter}/rms-execution-audit.json"
    --fused-rms "${_fused_rms_enabled}"
    --fused-graph "${_fused_graph_enabled}"
    RESULT_VARIABLE _result)
  if(NOT _result EQUAL 0)
    message(FATAL_ERROR "Direct native provider registration generation failed")
  endif()
  include("${_registration}/sources.cmake")
  if(INFINIOPS_ENABLE_NVIDIA AND NOT INFINIOPS_LM_DIRECT_NVIDIA_COPY)
    set_source_files_properties("${_registration}/register_lm_native_nvidia_copy_0.cu" PROPERTIES
      INCLUDE_DIRECTORIES "${PROJECT_SOURCE_DIR}/providers"
      COMPILE_DEFINITIONS "INFINIOPS_NVIDIA_COPY_SHARED_METADATA=$<BOOL:${INFINIOPS_LM_SHARED_COPY_METADATA}>")
  endif()
  infiniops_apply_lm_direct_registrations("${_registration}")
  set(INFINIOPS_LM_COMPAT_INCLUDE "${_compat}" PARENT_SCOPE)
  set(INFINIOPS_LM_REGISTRATION_SOURCES "${INFINIOPS_LM_REGISTRATION_SOURCES}" PARENT_SCOPE)
  set(INFINIOPS_LM_ADD_ADAPTER_DIR "${_add_adapter}" PARENT_SCOPE)
  set(INFINIOPS_LM_RMS_ADAPTER_DIR "${_rms_adapter}" PARENT_SCOPE)
  set(INFINIOPS_LM_COPY_ADAPTER_DIR "${_copy_adapter}" PARENT_SCOPE)
  set(INFINIOPS_LM_STORAGE_AUDIT "${_registration}/legacy-object-storage-audit.json" PARENT_SCOPE)
  set(INFINIOPS_LM_PROVIDER_OVERRIDE_AUDIT "${_registration}/provider-overrides-audit.json" PARENT_SCOPE)
  file(GLOB_RECURSE _inputs CONFIGURE_DEPENDS
    "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777/src/*"
    "${_package}/src/*" "${_package}/scripts/*" "${_package}/patches/*"
    "${_package}/cmake/*" "${_package}/LICENSES/*" "${_compatibility_root}/adapters/*")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_inputs}
    "${_dispatch_generator}" "${_dispatch_profile}"
    ${_contract_files} ${_compatibility_maps}
    "${_compat_generator}"
    "${PROJECT_SOURCE_DIR}/legacy/tools/generate_native_registration.py"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_add.py"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_rms.py"
    "${PROJECT_SOURCE_DIR}/tools/prepare_native_copy.py"
    "${PROJECT_SOURCE_DIR}/providers/nvidia/cuda/copy/shared_metadata.h"
    "${PROJECT_SOURCE_DIR}/providers/common/weak_resource_cache.h"
    "${PROJECT_SOURCE_DIR}/tools/verify_native_inputs.py"
    "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/stack.lock.json"
    "${PROJECT_SOURCE_DIR}/profiles/infini_lm/inputs/lm-inventory.json"
    "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-1ca4777/public-inputs.json"
    "${_package}/source-manifest.json" "${_package}/THIRD_PARTY.txt")
endfunction()

function(infiniops_attach_lm_compat target)
  set(_package "${PROJECT_SOURCE_DIR}/providers/lm_native")
  target_sources(${target} PRIVATE ${INFINIOPS_LM_REGISTRATION_SOURCES}
    ${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES} "${INFINIOPS_LM_DISPATCH_SOURCE}")
  target_include_directories(${target} SYSTEM BEFORE PUBLIC
    $<BUILD_INTERFACE:${INFINIOPS_LM_COMPAT_INCLUDE}>)
  target_include_directories(${target} SYSTEM PRIVATE "${_package}/src"
    "${_package}" "${PROJECT_SOURCE_DIR}/legacy/lm" "${PROJECT_SOURCE_DIR}/providers/common"
    "${INFINIOPS_LM_ADD_ADAPTER_DIR}" "${INFINIOPS_LM_RMS_ADAPTER_DIR}")
  # Only this build-private NVIDIA header overrides its pinned source. Other
  # CUDA-like platforms and all public declarations keep the original path.
  target_include_directories(${target} BEFORE PRIVATE "${INFINIOPS_LM_COPY_ADAPTER_DIR}")
  target_compile_definitions(${target} PRIVATE WITH_CPU=1)
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  if(INFINIOPS_ENABLE_NVIDIA)
    # Upstream generated Call/dispatch units use NVCC in this recipe, including
    # CPU implementations. Preserve that frontend for migrated bridge bodies.
    set_source_files_properties(${INFINIOPS_LM_COMPAT_BRIDGE_SOURCES}
      PROPERTIES LANGUAGE CUDA)
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/NvidiaProviders.cmake")
    infiniops_attach_fixed_lm_nvidia(${target} "${_package}")
  endif()
  infiniops_install_headers("${INFINIOPS_LM_COMPAT_INCLUDE}")
  install(DIRECTORY "${_package}/LICENSES/"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
  # The audit is inspectable; private adapters are deliberately not SDK headers.
  install(FILES "${INFINIOPS_LM_ADD_ADAPTER_DIR}/add-execution-audit.json"
    "${INFINIOPS_LM_RMS_ADAPTER_DIR}/rms-execution-audit.json"
    "${INFINIOPS_LM_COPY_ADAPTER_DIR}/copy-execution-audit.json"
    "${INFINIOPS_LM_STORAGE_AUDIT}"
    "${INFINIOPS_LM_PROVIDER_OVERRIDE_AUDIT}"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/InfiniOps/migration")
  install(FILES "${_package}/THIRD_PARTY.txt"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps" RENAME Pinned-InfiniOps-THIRD_PARTY.txt)
  # generate_compat copies exactly the public helper closure. Installing the
  # private source tree here could overwrite its rewritten compatibility shims.
endfunction()
