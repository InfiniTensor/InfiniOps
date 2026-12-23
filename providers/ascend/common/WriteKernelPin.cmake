cmake_minimum_required(VERSION 3.18)
file(SHA256 "${INPUT}" digest)
string(TOUPPER "${NAME}" name)
file(CONFIGURE OUTPUT "${OUTPUT}"
  CONTENT "#pragma once\n#define INFINIOPS_@name@_SHA256 \"@digest@\"\n" @ONLY)
