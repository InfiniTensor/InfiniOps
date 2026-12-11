# Preserve the package path used by older Ascend build recipes.
set(_ascend_legacy_alias "${CMAKE_CURRENT_LIST_DIR}/provider-package.alias")
file(READ "${_ascend_legacy_alias}" _ascend_legacy_package)
string(STRIP "${_ascend_legacy_package}" _ascend_legacy_package)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_ascend_legacy_alias}")
include("${CMAKE_CURRENT_LIST_DIR}/${_ascend_legacy_package}/provider-package.cmake")
