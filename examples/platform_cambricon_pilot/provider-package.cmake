# Preserve direct inclusion by older Cambricon build recipes.
set(_cambricon_legacy_alias "${CMAKE_CURRENT_LIST_DIR}/provider-package.alias")
file(READ "${_cambricon_legacy_alias}" _cambricon_legacy_package)
string(STRIP "${_cambricon_legacy_package}" _cambricon_legacy_package)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_cambricon_legacy_alias}")
include("${CMAKE_CURRENT_LIST_DIR}/${_cambricon_legacy_package}/provider-package.cmake")
