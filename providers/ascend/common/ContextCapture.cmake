include_guard(GLOBAL)
include("${CMAKE_CURRENT_LIST_DIR}/Cann82.cmake")

# Keep the runtime, executor and operator library checks identical across
# context-workspace providers. The pins are specific to this graph profile.
function(infiniops_verify_cann82_context_capture toolkit)
  infiniops_require_cann82_input("${toolkit}/lib64/libascendcl.so"
    3b490d0a8f718eec846b76f2696e2d084e84e607015cbc668b3ddca6a4c4cdda "capture-qualified ascendcl")
  infiniops_require_cann82_input("${toolkit}/lib64/libnnopbase.so"
    169e69b8fc3fc0e1f4ce0895fb8d535eaf80feb52b7574e26c50b7046580b6ce "capture-qualified nnopbase")
  infiniops_verify_cann82_opapi("${toolkit}")
endfunction()
