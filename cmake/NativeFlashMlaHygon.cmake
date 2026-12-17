# Build the pinned Hygon FlashMLA kernels with their HIP compiler mode.
function(infiniops_add_hygon_flashmla target)
    set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/..")
    set(INFINIOPS_HYGON_FLASHMLA_ROOT "${PROJECT_SOURCE_DIR}/third_party/flashmla_hygon"
        CACHE PATH "Pinned HYGON-AI FlashMLA-das source directory")
    option(INFINIOPS_FETCH_HYGON_FLASHMLA "Initialize the pinned Hygon FlashMLA submodule" ON)
    if(INFINIOPS_FETCH_HYGON_FLASHMLA)
        if(NOT INFINIOPS_HYGON_FLASHMLA_ROOT STREQUAL "${PROJECT_SOURCE_DIR}/third_party/flashmla_hygon")
            message(FATAL_ERROR "For pre-staged FlashMLA sources set INFINIOPS_FETCH_HYGON_FLASHMLA=OFF")
        endif()
        execute_process(
            COMMAND bash "${PROJECT_SOURCE_DIR}/scripts/fetch-flashmla-hygon.sh"
            RESULT_VARIABLE _result)
        if(NOT _result STREQUAL "0")
            message(FATAL_ERROR "Cannot prepare the pinned HYGON-AI FlashMLA-das sources")
        endif()
    endif()
    if(NOT EXISTS "${INFINIOPS_HYGON_FLASHMLA_ROOT}/csrc/gfx93/decode/sparse_fp8/splitkv_mla.cuh"
       OR NOT EXISTS "${INFINIOPS_HYGON_FLASHMLA_ROOT}/csrc/hytlass/include/hytlass/numeric_conversion.h")
        message(FATAL_ERROR "Missing FlashMLA-das or HYTLASS. Run scripts/fetch-flashmla-hygon.sh")
    endif()
    set(_source "${INFINIOPS_HYGON_FLASHMLA_ROOT}/csrc")
    set(_bridge "${_root}/src/native/cuda/hygon/flash_mla")
    find_program(_flashmla_aicc NAMES aicc HINTS "${DTK_ROOT}/bin" REQUIRED)
    find_program(_hipify NAMES hipify-perl HINTS "${DTK_ROOT}/hip/bin/hipify" REQUIRED)
    set(_hip "${CMAKE_CURRENT_BINARY_DIR}/hygon-flashmla/hip")
    file(GLOB _inputs CONFIGURE_DEPENDS "${_source}/*.h")
    foreach(_dir IN ITEMS gfx9/decode/combine gfx9/decode/get_decoding_sched_meta
                          gfx93/decode/sparse_fp8 kerutils/include)
        file(GLOB_RECURSE _files CONFIGURE_DEPENDS "${_source}/${_dir}/*.cu"
            "${_source}/${_dir}/*.cuh" "${_source}/${_dir}/*.h")
        list(APPEND _inputs ${_files})
    endforeach()
    set(_headers)
    foreach(_input IN LISTS _inputs)
        file(RELATIVE_PATH _rel "${_source}" "${_input}")
        set(_output "${_hip}/${_rel}")
        get_filename_component(_dir "${_output}" DIRECTORY)
        add_custom_command(OUTPUT "${_output}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${_dir}"
            COMMAND "${_hipify}" -o "${_output}" "${_input}"
            DEPENDS "${_input}" VERBATIM)
        list(APPEND _headers "${_output}")
    endforeach()
    set(_hip_sources
        "${_hip}/gfx9/decode/combine/combine.cu"
        "${_hip}/gfx9/decode/get_decoding_sched_meta/get_decoding_sched_meta.cu"
        "${_hip}/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h64.cu"
        "${_bridge}/bridge.hip"
        "${_hip}/gfx93/decode/sparse_fp8/instantiations/model1_persistent_h16.cu")

    set(_objects)
    foreach(_src IN LISTS _hip_sources)
        get_filename_component(_name "${_src}" NAME_WE)
        set(_object "${CMAKE_CURRENT_BINARY_DIR}/hygon-flashmla/${_name}.o")
        add_custom_command(OUTPUT "${_object}"
            COMMAND "${CMAKE_COMMAND}" -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/hygon-flashmla"
            COMMAND "${CMAKE_COMMAND}" -E env CPLUS_INCLUDE_PATH= C_INCLUDE_PATH= CPATH=
                "${_flashmla_aicc}" --rocm-path=${DTK_ROOT} --hip-path=${DTK_ROOT}/hip
                -x hip -c "${_src}" -o "${_object}" -MD -MF "${_object}.d"
                -O3 -std=c++20 -fPIC -w -D__HIP_PLATFORM_AMD__ -D__HIP_PLATFORM_HCC__
                -DUSE_ROCM -DFLASH_MLA_BF16_TYPE=1 -DHIP_ENABLE_WARP_SYNC_BUILTINS=1 -DDCU_ASM
                -ffast-math -fno-finite-math-only --offload-arch=${HYGON_ARCH}
                -mcode-object-version=5 -fno-gpu-rdc --gpu-max-threads-per-block=256
                -mllvm=-support-768-vgprs=true -mllvm=-disable-machine-sink -mllvm=-disable-code-sink
                -mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false
                -mllvm=-allow-gvn-convergent-call=true -mllvm=-disallow-uniform-vmed3-combine=true
                -mllvm=-hcu-pre-emit-load-store-opt=false -mllvm=-amdgpu-early-inline-all=true
                -mllvm=-amdgpu-function-calls=false
                "-I${_hip}" "-I${_hip}/kerutils/include" "-I${_hip}/gfx93"
                "-I${_source}/hytlass/include" "-I${DTK_ROOT}/include" "-I${_bridge}"
            DEPFILE "${_object}.d"
            DEPENDS "${_src}" "${_bridge}/bridge.hpp" ${_headers}
            VERBATIM)
        list(APPEND _objects "${_object}")
    endforeach()
    add_custom_target(${target} DEPENDS ${_objects})
    set_property(TARGET ${target} PROPERTY INFINIOPS_OBJECTS "${_objects}")
    install(FILES "${INFINIOPS_HYGON_FLASHMLA_ROOT}/LICENSE"
                  "${INFINIOPS_HYGON_FLASHMLA_ROOT}/THIRD_PARTY_NOTICES.md"
            DESTINATION share/infiniops/licenses/flashmla-hygon)
    install(DIRECTORY "${INFINIOPS_HYGON_FLASHMLA_ROOT}/LICENSES"
            DESTINATION share/infiniops/licenses/flashmla-hygon)
    install(FILES "${INFINIOPS_HYGON_FLASHMLA_ROOT}/csrc/hytlass/LICENSE.txt"
                  "${INFINIOPS_HYGON_FLASHMLA_ROOT}/csrc/hytlass/THIRD_PARTY_NOTICES.md"
            DESTINATION share/infiniops/licenses/flashmla-hygon/hytlass)
endfunction()
