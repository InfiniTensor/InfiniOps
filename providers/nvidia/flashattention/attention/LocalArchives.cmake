# FetchContent uses the first declaration. Keep the shared, immutable source
# module's checksums and source subdirectories, changing only the transport.
include(FetchContent)
if(FETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION OR FETCHCONTENT_SOURCE_DIR_FLASH_ATTENTION_CUTLASS OR
   IS_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../third_party/flash-attention-source" OR
   IS_DIRECTORY "${CMAKE_CURRENT_LIST_DIR}/../third_party/flash-attention-cutlass-source")
  message(FATAL_ERROR "FlashAttention archive inputs conflict with local source overrides")
endif()
cmake_policy(PUSH)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(flash_attention
  URL "${INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR}/flash.tgz"
  URL_HASH SHA256=64391cfec73fc5a25932b2c0c2fb3b4d9f97af001164e5220af21049fc17e04e
  SOURCE_SUBDIR csrc/flash_attn/src)
FetchContent_Declare(flash_attention_cutlass
  URL "${INFINIOPS_NVIDIA_FLASH_ARCHIVE_DIR}/cutlass.tgz"
  URL_HASH SHA256=f2a3a9df5e6f010c8b02716aa2644a6f071827fafa606fac5f5241cab6a1ab56
  SOURCE_SUBDIR include)
cmake_policy(POP)
