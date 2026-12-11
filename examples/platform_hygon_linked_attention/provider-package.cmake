# Preserve the package path used by older Hygon build recipes.
set(_hygon_legacy_alias "${CMAKE_CURRENT_LIST_DIR}/provider-package.alias")
file(READ "${_hygon_legacy_alias}" _hygon_legacy_package)
string(STRIP "${_hygon_legacy_package}" _hygon_legacy_package)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_hygon_legacy_alias}")
include("${CMAKE_CURRENT_LIST_DIR}/${_hygon_legacy_package}/provider-package.cmake")
