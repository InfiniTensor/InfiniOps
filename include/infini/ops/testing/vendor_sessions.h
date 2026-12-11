#pragma once
#include <infini/ops/testing/runner.h>
namespace infini::ops::testing {
std::unique_ptr<Session> make_ascend_session(int);
std::unique_ptr<Session> make_cambricon_session(int);
}
