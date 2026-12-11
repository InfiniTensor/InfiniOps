#define main mixed_graph_main
#include "mixed_graph.cc"
#undef main

extern "C" int run_mixed_graph(const char *output) {
  char name[] = "mixed_graph";
  std::string path(output);
  char *args[] = {name, path.data()};
  const int result = mixed_graph_main(2, args);
  std::cout.flush();
  return result;
}
