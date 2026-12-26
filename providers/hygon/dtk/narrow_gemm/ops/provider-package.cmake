if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Narrow GEMM needs a Hygon InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../common/HipRuntime.cmake")
set(_nn_blas "${_hygon_dtk_root}/lib/librocblas.so")
file(SHA256 "${_nn_blas}" _nn_hash)
if(NOT _nn_hash STREQUAL "4c8e0ddc36b12a967686fd833493d6ef40acb4015f6ea3842bb20a978dc24fe4")
  message(FATAL_ERROR "Narrow GEMM solution indices require the qualified DTK 26.04 rocBLAS")
endif()
set(_nn_tensile "${_hygon_dtk_root}/lib/rocblas/library_gpu5/TensileLibrary_Type_SS_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx936")
file(SHA256 "${_nn_tensile}.dat" _nn_dat)
file(SHA256 "${_nn_tensile}.co" _nn_co)
if(NOT _nn_dat STREQUAL "de704be002084f16471377ea9136311492aafa141f064db0ded0a33da3dc6735" OR
   NOT _nn_co STREQUAL "05aa79533f240eab75c82fd9e7e46469f1cfd2b89f93fd09455585fe42f2514c")
  message(FATAL_ERROR "Unqualified narrow GEMM solution catalog or code object")
endif()

# Isolate native rocBLAS headers from the DTK CUDA compatibility declarations.
if(NOT TARGET infiniops_hygon_tile128)
  add_library(infiniops_hygon_tile128 STATIC "${CMAKE_CURRENT_LIST_DIR}/submit.cc")
  set_target_properties(infiniops_hygon_tile128 PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_compile_features(infiniops_hygon_tile128 PRIVATE cxx_std_17)
  target_include_directories(infiniops_hygon_tile128 PRIVATE "${_hygon_dtk_root}/include")
  target_compile_definitions(infiniops_hygon_tile128 PRIVATE __HIP_PLATFORM_AMD__)
endif()
infiniops_add_implementation_tree(NAME hygon_narrow DEVICE hygon
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES infiniops_hygon_tile128 CUDA::cudart "${_nn_blas}" "${_hygon_dtk_hip_runtime}"
  PRIVATE_HEADERS provider-package.cmake submit.h submit.cc ../../gemm/handle_policy.h)
