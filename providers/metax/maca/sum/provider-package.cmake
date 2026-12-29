if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX Sum requires the MACA InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../VerifySDK.cmake")
if(InfiniRT_METAX_ROOT)
  set(_metax_sum_root "${InfiniRT_METAX_ROOT}")
else()
  set(_metax_sum_root "/opt/maca")
endif()
infiniops_verify_maca_sdk("${_metax_sum_root}")
if(NOT EXISTS "${_metax_sum_root}/lib/libmcdnn.so")
  message(FATAL_ERROR "MetaX Sum requires libmcdnn.so")
endif()
infiniops_add_provider_package(NAME metax_maca_sum ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS reduction/sum SOURCES sum.cc
  PRIVATE_HEADERS ../training_backend.h ../common/primary_handle.h ../common/synchronous_dnn.h
    ../common/transpose_columns.cuh ../stream_context.h ../../../common/workspace.h
  LANGUAGES CXX CUDA_RUNTIME maca
  INCLUDE_DIRS "${_metax_sum_root}/include"
  LINK_LIBRARIES InfiniRT::BackendRuntime "${_metax_sum_root}/lib/libmcdnn.so")
target_compile_options(infiniops_package_metax_maca_sum PRIVATE -x maca -std=c++17)

option(INFINIOPS_METAX_SUM_PACKED_COLUMNS
  "Extend unsupported packed BF16 column Sum bindings on qualified C500" ON)
if(INFINIOPS_METAX_SUM_PACKED_COLUMNS)
  target_compile_definitions(infiniops_package_metax_maca_sum PRIVATE INFINIOPS_METAX_SUM_PACKED_COLUMNS=1)
endif()

if(INFINIOPS_ENABLE_TUNING)
  set_property(TARGET infiniops_package_metax_maca_sum APPEND PROPERTY
    INFINIOPS_TUNING_IDS metax.maca.sum.four)
endif()

option(INFINIOPS_METAX_DENSE_COLUMN_TREE
  "Use the pinned FP32 tree for dense BF16 columns with a partial row tile" OFF)
if(INFINIOPS_METAX_DENSE_COLUMN_TREE)
  target_compile_definitions(infiniops_package_metax_maca_sum PRIVATE INFINIOPS_METAX_DENSE_COLUMN_TREE=1)
endif()
