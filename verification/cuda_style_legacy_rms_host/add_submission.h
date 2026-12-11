#pragma once
namespace infini::ops::cuda_style {
template <class Backend> class AddSubmission {
public:
  template <class... T> explicit AddSubmission(T&&...) {}
  template <class... T> void run(T&&...) const {}
};
}
