"""Generate the same standalone SDK guard for every ATen source package."""
import argparse
import json
import re
from pathlib import Path

_DEVICES = {"cpu", "nvidia", "metax", "hygon", "cambricon", "ascend"}


def sdk_guard(device, version):
    if device not in _DEVICES or not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_.+-]+", version):
        raise ValueError("invalid target device or Torch version")
    # No dependency on the generating checkout, Python imports or a sibling
    # package. Include this before registering any build targets.
    return r'''# Generated ATen SDK identity
set(_aten_release_file "${INFINIOPS_ATEN_TORCH}/version.py")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_aten_release_file}")
set(_aten_version "")
if(INFINIOPS_ATEN_TORCH AND EXISTS "${_aten_release_file}")
  file(STRINGS "${_aten_release_file}" _aten_release REGEX "^__version__[ :]*[^=]*=")
  list(LENGTH _aten_release _aten_count)
  if(_aten_count EQUAL 1 AND _aten_release MATCHES "^[^=]*= *['\"]([^'\"]+)['\"]")
    set(_aten_version "${CMAKE_MATCH_1}")
  endif()
endif()
if(NOT "${INFINIOPS_ATEN_DEVICE}" STREQUAL "@DEVICE@" OR NOT "${_aten_version}" STREQUAL "@TORCH@")
  message(FATAL_ERROR "ATen package requires @DEVICE@ and Torch @TORCH@")
endif()
'''.replace("@DEVICE@", device).replace("@TORCH@", version)


def bind_target(root, device, version):
    path = root / "provider-package.cmake"
    guard = sdk_guard(device, version)
    body = path.read_text()
    if body.startswith(guard):
        return
    if body.startswith("# Generated ATen SDK identity"):
        raise ValueError("cannot retarget an existing package")
    path.write_text(guard + body)


def upgrade_trial(root):
    """Refresh only the build template on an unqualified source trial."""
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("trial") is not True:
        raise ValueError("expected an unqualified trial")
    bind_target(root, manifest["device"], manifest["torch"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", nargs="+", type=Path)
    for package in parser.parse_args().trial:
        upgrade_trial(package)
