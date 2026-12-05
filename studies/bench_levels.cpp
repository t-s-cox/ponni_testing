#include "WorkspaceLevelsL1.hpp"
#include "WorkspaceLevelsL2.hpp"
#include "WorkspaceLevelsL3.hpp"
#include "WorkspaceLevelsL4.hpp"
#include "WorkspaceLevelsL5.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <type_traits>
#include <vector>

using exec_space = Kokkos::DefaultExecutionSpace;
using mem_space = exec_space::memory_space;
using matrix_t = Kokkos::View<float**,Kokkos::LayoutRight,mem_space>;
using range = Kokkos::RangePolicy<exec_space>;
int constexpr num_inputs = 12;
int constexpr num_outputs = 4;

template <template <class...> class level_model>
void bench_level(int level, matrix_t const & inputs, matrix_t const & level1_outputs, std::FILE * csv, char const * device,
                 double target_seconds, int trials) {
  level_model<float> model;
  std::string error;
  std::string const weights = std::string(levels_dir) + "/L" + std::to_string(level) + "/weights.ponni";
  if (!model.load_weights(weights,&error)) {
    std::printf("cannot load %s: %s\n", weights.c_str(), error.c_str());
    std::exit(1);
  }
  int const batch = inputs.extent_int(1);
  matrix_t outputs("outputs",num_outputs,batch);
  for (int w = 0; w < 3; w++) model.infer_batch(inputs,outputs);
  Kokkos::fence();
  Kokkos::Timer probe;
  model.infer_batch(inputs,outputs);
  Kokkos::fence();
  int const repeats = static_cast<int>(std::clamp(std::ceil(target_seconds / std::max(probe.seconds(),1e-9)),1.0,1e6));
  std::vector<double> samples;
  for (int t = 0; t < trials; t++) {
    Kokkos::Timer timer;
    for (int r = 0; r < repeats; r++) model.infer_batch(inputs,outputs);
    Kokkos::fence(); //gpu launches are asynchronous, so only a fence marks the end of the work
    samples.push_back(timer.seconds() / repeats);
  }
  std::sort(samples.begin(),samples.end());
  double const seconds = samples[trials / 2]; //median
  if (level == 1) Kokkos::deep_copy(level1_outputs,outputs);
  float max_diff = 0;
  int differing = 0;
  Kokkos::parallel_reduce("compare",range(0,batch),KOKKOS_LAMBDA(int b, float & m, int & d) {
    for (int i = 0; i < num_outputs; i++) {
      float const diff = Kokkos::abs(outputs(i,b) - level1_outputs(i,b));
      m = Kokkos::max(m,diff);
      if (diff != 0.f) d++;
    }
  },Kokkos::Max<float>(max_diff),differing);
  std::fprintf(csv,"%d,%s,%d,%.6e,%.6e,%.3e,%d\n", level, device, batch, seconds, seconds / batch * 1e9, max_diff, differing);
  std::printf("level %d  %s  batch %9d  %10.3f ns/sample  vs level 1: max |diff| %.2e, %d values differ\n",
              level, device, batch, seconds / batch * 1e9, max_diff, differing);
}

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  std::string output = "levels.csv";
  int max_log2 = 22;
  double target_seconds = 0.1;
  int trials = 5;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--output"         && i+1 < argc) output = argv[++i];
    else if (arg == "--max-log2"       && i+1 < argc) max_log2 = std::atoi(argv[++i]);
    else if (arg == "--target-seconds" && i+1 < argc) target_seconds = std::atof(argv[++i]);
    else if (arg == "--trials"         && i+1 < argc) trials = std::atoi(argv[++i]);
    else {
      std::printf("usage: %s [--output FILE.csv] [--max-log2 K] [--target-seconds S] [--trials T]\n", argv[0]);
      return 2;
    }
  }
  char const * const device = std::is_same_v<mem_space,Kokkos::HostSpace> ? "cpu" : "gpu";
  std::printf("execution space: %s (%s)\n", exec_space::name(), device);
  Kokkos::View<float*,mem_space> scratch("warm_up",1 << 20);
  Kokkos::Timer warm_up; //about one second of work, so the clocks reach full speed before any timing
  while (warm_up.seconds() < 1.0) {
    Kokkos::parallel_for("warm_up",range(0,1 << 20),KOKKOS_LAMBDA(int i) {
      float value = scratch(i);
      for (int k = 0; k < 256; k++) value = value * 0.999f + 1.f;
      scratch(i) = value;
    });
    Kokkos::fence();
  }
  std::FILE * csv = std::fopen(output.c_str(),"w");
  if (!csv) {
    std::printf("cannot write %s\n", output.c_str());
    return 1;
  }
  std::fprintf(csv,"level,device,batch,seconds_per_call,ns_per_sample,max_diff_vs_level1,differing_values\n");
  for (int k = 0; k <= max_log2; k++) {
    int const batch = 1 << k;
    matrix_t inputs("inputs",num_inputs,batch), level1_outputs("level1_outputs",num_outputs,batch);
    Kokkos::parallel_for("fill",range(0,batch),KOKKOS_LAMBDA(int b) {
      for (int f = 0; f < num_inputs; f++) {
        std::uint64_t z = 0x9e3779b97f4a7c15ull * (std::uint64_t(b) * num_inputs + f + 1); //splitmix64: values in [-1, 1)
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        inputs(f,b) = static_cast<float>((z ^ (z >> 31)) >> 40) / float(1 << 23) - 1.f;
      }
    });
    bench_level<ponni::generated::WorkspaceLevelsL1>(1,inputs,level1_outputs,csv,device,target_seconds,trials);
    bench_level<ponni::generated::WorkspaceLevelsL2>(2,inputs,level1_outputs,csv,device,target_seconds,trials);
    bench_level<ponni::generated::WorkspaceLevelsL3>(3,inputs,level1_outputs,csv,device,target_seconds,trials);
    bench_level<ponni::generated::WorkspaceLevelsL4>(4,inputs,level1_outputs,csv,device,target_seconds,trials);
    bench_level<ponni::generated::WorkspaceLevelsL5>(5,inputs,level1_outputs,csv,device,target_seconds,trials);
  }
  std::fclose(csv);
  std::printf("results in %s\n", output.c_str());
  return 0;
}
