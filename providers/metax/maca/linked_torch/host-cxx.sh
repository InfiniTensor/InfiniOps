#!/bin/sh
# CMake appends the project compiler before the original compiler arguments.
host_cxx="$1"
shift 2
exec "$host_cxx" "$@"
