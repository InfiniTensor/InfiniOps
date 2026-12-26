#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
struct Vocab {
  const float *x;
  const unsigned *targets;
  float *loss;
  float *maxima;
  float *inverse;
  const float *grad;
  float *dx;
  int rows;
  int width;
};
void vocab_ordered(Vocab args, cnrtQueue_t queue);
void vocab_vector(Vocab args, cnrtQueue_t queue);
void vocab(Vocab args, cnrtQueue_t queue);
}
