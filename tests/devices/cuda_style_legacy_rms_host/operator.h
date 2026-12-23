#pragma once
#include <cassert>
namespace infini::ops {
template <class T> class Operator {
public:
  void set_stream(void *p) { stream_=p; }
protected:
  void *stream_ = nullptr;
};
}
