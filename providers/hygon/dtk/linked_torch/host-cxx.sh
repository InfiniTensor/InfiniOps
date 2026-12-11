#!/bin/sh
# The DTK compiler builds device units. The frozen Torch wrapper is host C++.
host_cxx="$1"
shift 2
exec "$host_cxx" "$@"
