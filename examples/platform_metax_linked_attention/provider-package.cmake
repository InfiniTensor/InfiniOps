# Preserve the package path used by existing MetaX build recipes.
set(_metax_legacy_alias "${CMAKE_CURRENT_LIST_DIR}/provider-package.alias")
file(READ "${_metax_legacy_alias}" _metax_legacy_package)
string(STRIP "${_metax_legacy_package}" _metax_legacy_package)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_metax_legacy_alias}")
include("${CMAKE_CURRENT_LIST_DIR}/${_metax_legacy_package}/provider-package.cmake")
