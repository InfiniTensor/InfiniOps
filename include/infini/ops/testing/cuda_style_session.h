#pragma once
#include <infini/ops/testing/runner.h>
namespace infini::ops::testing {
std::unique_ptr<Session> make_nvidia_session(int);
std::unique_ptr<Session> make_metax_session(int);
std::unique_ptr<Session> make_hygon_session(int);
}
