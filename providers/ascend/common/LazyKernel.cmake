include_guard(GLOBAL)

# CANN 9.1 generates a constructor that checks the active SoC. Link the
# original archive only into a private DSO, never into the provider itself.
function(infiniops_ascend_lazy_kernel package name archive toolkit)
  find_package(OpenSSL REQUIRED COMPONENTS Crypto)
  set(sidecar "infiniops_ascend_${name}")
  set(generated "${PROJECT_BINARY_DIR}/generated/${sidecar}")
  set(exports "${generated}/exports.map")
  set(pin "${generated}/${name}_pin.h")
  set(writer "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/WriteKernelPin.cmake")
  file(MAKE_DIRECTORY "${generated}")

  # A link map alone does not cause archive members to be extracted.
  # Require every launcher and hide the embedded vendor runtime symbols.
  set(symbols "")
  set(options "")
  foreach(symbol IN LISTS ARGN)
    string(APPEND symbols "    ${symbol};\n")
    list(APPEND options "LINKER:--require-defined=${symbol}")
  endforeach()
  file(CONFIGURE OUTPUT "${exports}" CONTENT "{\n  global:\n@symbols@  local: *;\n};\n" @ONLY)
  add_library(${sidecar} SHARED "${exports}")
  set_target_properties(${sidecar} PROPERTIES LINKER_LANGUAGE CXX
    SKIP_BUILD_RPATH TRUE INSTALL_RPATH "" INSTALL_RPATH_USE_LINK_PATH FALSE
    LINK_DEPENDS "${exports}")
  target_link_options(${sidecar} PRIVATE ${options} "LINKER:-z,defs"
    "LINKER:-Bsymbolic-functions" "LINKER:--version-script=${exports}")
  target_link_libraries(${sidecar} PRIVATE ${archive})
  foreach(component IN ITEMS runtime profapi error_manager ascendalog platform mmpa c_sec ascendcl unified_dlog)
    target_link_libraries(${sidecar} PRIVATE "${toolkit}/lib64/lib${component}.so")
  endforeach()
  install(TARGETS ${sidecar} LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}")

  # A file dependency renews this package's pin on relink, including when
  # the compiler or archive changes without a CMake reconfiguration.
  add_custom_command(OUTPUT "${pin}"
    COMMAND "${CMAKE_COMMAND}" "-DINPUT=$<TARGET_FILE:${sidecar}>" "-DOUTPUT=${pin}"
            "-DNAME=${name}" -P "${writer}"
    DEPENDS ${sidecar} "${writer}" VERBATIM)
  add_custom_target(${sidecar}_pin DEPENDS "${pin}")
  add_dependencies(${package} ${sidecar}_pin)
  target_include_directories(${package} PRIVATE "${generated}")
  target_link_libraries(${package} PRIVATE OpenSSL::Crypto ${CMAKE_DL_LIBS})
endfunction()
