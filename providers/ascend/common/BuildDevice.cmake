# CANN consumes intermediate objects during linking. Embedding the configure
# shell's PATH in ExternalProject's build rule invalidates a completed build
# when a user re-sources the toolkit. Resolve the inherited path at build time.
set(ENV{PATH} "${compiler_bin}:$ENV{PATH}")
set(ENV{CPLUS_INCLUDE_PATH} "${cxx_includes}")
execute_process(COMMAND "${CMAKE_COMMAND}" --build "${binary_dir}" --target "${kernel_target}"
                RESULT_VARIABLE status)
if(NOT status STREQUAL "0")
  message(FATAL_ERROR "AscendC failed to build ${kernel_target} (${status})")
endif()
