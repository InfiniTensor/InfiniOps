set(INFINIOPS_TUNING_DEPLOYMENT "local" CACHE STRING "Immutable kernel, numerical policy and runner revision")
set(INFINIOPS_TUNING_EMBED "" CACHE FILEPATH "Qualified IOT1 table to embed")
if(NOT INFINIOPS_TUNING_DEPLOYMENT MATCHES "^[a-zA-Z0-9._-]+$")
  message(FATAL_ERROR "Specify INFINIOPS_TUNING_DEPLOYMENT for the qualified build")
endif()
set(INFINIOPS_TUNING_CRYPTO_LIBRARY "" CACHE FILEPATH "Optional absolute path to a deployment-provided OpenSSL libcrypto")
if(INFINIOPS_TUNING_CRYPTO_LIBRARY)
  if(NOT IS_ABSOLUTE "${INFINIOPS_TUNING_CRYPTO_LIBRARY}" OR NOT EXISTS "${INFINIOPS_TUNING_CRYPTO_LIBRARY}")
    message(FATAL_ERROR "Supply an existing absolute libcrypto path")
  endif()
  target_link_libraries(infiniops PRIVATE "${INFINIOPS_TUNING_CRYPTO_LIBRARY}")
  set_property(SOURCE profile.cc TARGET_DIRECTORY infiniops APPEND PROPERTY
    COMPILE_DEFINITIONS INFINIOPS_EXTERNAL_SHA256=1)
else()
  set(OPENSSL_USE_STATIC_LIBS TRUE)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  target_link_libraries(infiniops PRIVATE OpenSSL::Crypto)
endif()
if(UNIX AND NOT APPLE AND (NOT INFINIOPS_TUNING_CRYPTO_LIBRARY OR INFINIOPS_TUNING_CRYPTO_LIBRARY MATCHES "[.]a$"))
  # Do not interpose the host's EVP/OpenSSL symbols from a private archive.
  target_link_options(infiniops PRIVATE "LINKER:--exclude-libs,libcrypto.a")
endif()
install(FILES "${PROJECT_SOURCE_DIR}/tools/tuning/deploy.py"
              "${PROJECT_SOURCE_DIR}/tools/tuning/legacy_table.py"
              "${PROJECT_SOURCE_DIR}/tools/tuning/legacy_search.py"
              "${PROJECT_SOURCE_DIR}/tools/tuning/search.h"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/InfiniOps/tools/tuning)
target_sources(infiniops PRIVATE profile.cc)
set_property(SOURCE profile.cc TARGET_DIRECTORY infiniops
  APPEND PROPERTY INCLUDE_DIRECTORIES "${CMAKE_CURRENT_BINARY_DIR}")
file(SHA256 "${_generated}/providers.sha256" _lock)
# Selection tables also depend on resolved defaults, validation and encoding.
# Hash contents, never include build-directory paths in the deployment ID.
file(GLOB_RECURSE _rule_inputs CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/include/infini/ops/rules/*.h"
  "${PROJECT_SOURCE_DIR}/include/infini/ops/experimental/*.h")
if(EXISTS "${PROJECT_SOURCE_DIR}/include/infini/ops/source_provider.h")
  foreach(_package IN LISTS _provider_package_targets)
    get_property(_source_units TARGET ${_package} PROPERTY INFINIOPS_IMPLEMENTATIONS)
    if(_source_units)
      list(APPEND _rule_inputs "${PROJECT_SOURCE_DIR}/include/infini/ops/source_provider.h")
      break()
    endif()
  endforeach()
endif()
list(SORT _rule_inputs)
foreach(_input IN ITEMS "${_generated}/contract-index.json"
    "${_generated}/catalog.cc" "${_generated}/provider_assembly.cc"
    "${PROJECT_SOURCE_DIR}/tools/generate_tuning_codec.py"
    "${PROJECT_SOURCE_DIR}/tools/generate_contracts.py"
    "${PROJECT_SOURCE_DIR}/include/infini/ops/detail/rule_traits.h"
    "${PROJECT_SOURCE_DIR}/include/infini/ops/provider_sdk.h"
    "${CMAKE_CURRENT_SOURCE_DIR}/attach.cc.in" "${CMAKE_CURRENT_SOURCE_DIR}/profile.cc" "${CMAKE_CURRENT_SOURCE_DIR}/profile.inc.in"
    "${CMAKE_CURRENT_SOURCE_DIR}/selection.h" ${_rule_inputs} ${_profile_tuning_inputs})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
  file(SHA256 "${_input}" _digest)
  string(APPEND _lock "/${_digest}")
endforeach()
set(_bytes "")
if(INFINIOPS_TUNING_EMBED)
  file(SIZE "${INFINIOPS_TUNING_EMBED}" _length)
  if(_length GREATER 1048576 OR _length LESS 1)
    message(FATAL_ERROR "Invalid embedded profile size")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${INFINIOPS_TUNING_EMBED}")
  file(READ "${INFINIOPS_TUNING_EMBED}" _hex HEX)
  string(REGEX REPLACE "(..)" "0x\\1," _bytes "${_hex}")
endif()
set(_allowed "")
set(_recyclable "")
set(_declarations "")
set(_attach "")
set_property(SOURCE "${_generated}/product_registry.cc" TARGET_DIRECTORY infiniops
  APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_INSTALL_SELECTION=1)
set(_tool "${PROJECT_SOURCE_DIR}/tools/generate_tuning_codec.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_tool}")
foreach(_target IN LISTS _provider_package_targets)
  get_property(_platform TARGET ${_target} PROPERTY INFINIOPS_TUNING_TARGET)
  if(_selection_builtin_${_target})
    set(_platform "${_selection_builtin_${_target}}")
    set(_root "${PROJECT_SOURCE_DIR}")
  else()
    get_property(_root TARGET ${_target} PROPERTY INFINIOPS_PACKAGE_ROOT)
  endif()
  if(_platform AND _selection_inputs_${_target})
    get_property(_graph TARGET ${_target} PROPERTY INFINIOPS_TUNING_CAPTURE)
    set(_headers "")
    set(_body "")
    foreach(_spec IN LISTS _selection_inputs_${_target})
      set(_capture false)
      if(_graph OR _selection_capture_${_target}_${_spec})
        set(_capture true)
      endif()
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_spec}")
      execute_process(COMMAND "${Python3_EXECUTABLE}" -B "${_tool}" "${_spec}"
        --output-dir "${CMAKE_CURRENT_BINARY_DIR}" OUTPUT_VARIABLE _type
        OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
      set(_key "${_type}_key.h")
      string(APPEND _headers "#include \"${_key}\"\n")
      string(APPEND _body "  attach<contracts::${_type}>(registry, target_type, ${_capture}, identify_target,\n    [](Device dev, const auto &meta, const auto &attrs) { return tuning::workload_key(dev, meta, attrs); });\n")
    endforeach()
    set(_unit "${CMAKE_CURRENT_BINARY_DIR}/${_target}_selection.cc")
    configure_file(attach.cc.in "${_unit}" @ONLY)
    # Hash the semantic inputs instead of _unit, which embeds the package path.
    string(SHA256 _attachment "${_platform}/${_headers}/${_body}")
    string(APPEND _lock "/${_target}/${_attachment}")
    target_sources(${_target} PRIVATE "${_unit}")
    target_include_directories(${_target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}")
    string(APPEND _declarations "INFINIOPS_INTERNAL void attach_${_target}(Registry &);\n")
    string(APPEND _attach "  attach_${_target}(registry);\n")
  endif()
  get_property(_reusable TARGET ${_target} PROPERTY INFINIOPS_RECYCLABLE_PLAN_IDS)
  get_property(_ids TARGET ${_target} PROPERTY INFINIOPS_TUNING_IDS)
  # Include resolved policy, even if the provider sources are unchanged.
  get_property(_capture_policy TARGET ${_target} PROPERTY INFINIOPS_TUNING_CAPTURE)
  string(APPEND _lock "/${_target}/${_capture_policy}/${_ids}/${_reusable}")
  foreach(_id IN LISTS _ids)
    string(LENGTH "${_id}" _id_length)
    if(_id_length GREATER 256 OR NOT _id MATCHES "^[a-zA-Z0-9_.:@-]+$")
      message(FATAL_ERROR "Invalid tuning candidate ID")
    endif()
    if(_id IN_LIST _reusable)
      string(APPEND _recyclable "\"${_id}\",")
    endif()
    string(APPEND _allowed "\"${_id}\",")
  endforeach()
endforeach()
string(TOUPPER "${CMAKE_BUILD_TYPE}" _config)
string(APPEND _lock "/${CMAKE_SYSTEM_PROCESSOR}/${_config}/${CMAKE_CXX_COMPILER_ID}/${CMAKE_CXX_FLAGS}/${CMAKE_CXX_FLAGS_${_config}}/${CMAKE_CUDA_FLAGS}/${CMAKE_CUDA_FLAGS_${_config}}")
string(SHA256 _stamp "${INFINIOPS_TUNING_DEPLOYMENT}/${_lock}/${INFINIOPS_PINNED_RT_SHA256}/${INFINIOPS_LIBSTDCXX_ABI}/${CMAKE_CXX_COMPILER_VERSION}/${CMAKE_CUDA_COMPILER_VERSION}")
configure_file(profile.inc.in profile.inc @ONLY)
file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/deployment.txt" CONTENT "@_stamp@\n" @ONLY)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/deployment.txt" DESTINATION "${CMAKE_INSTALL_DATADIR}/InfiniOps")

file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/attach.inc" CONTENT
"@_declarations@
INFINIOPS_INTERNAL void attach_selection(Registry &registry) {
  (void)registry;
@_attach@}
" @ONLY)
