#include "Xor4Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

template <class scalar> using model_t = ponni::generated::Xor4Model<scalar>;
using exec_space = model_t<float>::execution_space;
using mem_space = model_t<float>::memory_space;
using grid_t = Kokkos::View<std::uint8_t**,Kokkos::LayoutRight,mem_space>;
using range = Kokkos::RangePolicy<exec_space>;
bool constexpr on_gpu = !std::is_same_v<mem_space,Kokkos::HostSpace>;

template <class scalar>
struct network_step { //named, so kernel_resources.py and ncu can find this kernel
  model_t<scalar> model;
  grid_t cur, next;
  int n;
  KOKKOS_INLINE_FUNCTION void operator()(int k) const {
    int const i = k / n, j = k % n;
    ponni::SArray<scalar,4> inputs;
    ponni::SArray<scalar,1> outputs;
    inputs(0) = cur(i == 0 ? n - 1 : i - 1,j); //north, south, east, west, with wrapped edges
    inputs(1) = cur(i == n - 1 ? 0 : i + 1,j);
    inputs(2) = cur(i,j == n - 1 ? 0 : j + 1);
    inputs(3) = cur(i,j == 0 ? n - 1 : j - 1);
    model.infer_one(inputs,outputs);
    next(i,j) = outputs(0) > scalar(0) ? 1 : 0;
  }
};

template <class scalar>
void bench(std::string const & generated_dir, bool half2, std::vector<double> const & patterns, std::vector<double> const & reference, //half2: fp16, two samples per __half2
           std::FILE * accuracy, std::FILE * timing, int max_log2, double target_seconds, int trials) {
  char const * const device = on_gpu ? "gpu" : "cpu";
  char const * const implementation = half2 ? "ponni infer_batch_half2" : "ponni infer_batch";
  char const * const precision = half2 ? "fp16" : std::is_same_v<scalar,double> ? "fp64" : "fp32";
  model_t<scalar> model;
  std::string error;
  if (!model.load_weights(generated_dir + "/weights.ponni",&error)) {
    std::printf("cannot load %s/weights.ponni: %s\n", generated_dir.c_str(), error.c_str());
    std::exit(1);
  }
  auto const infer = [&](auto const & inputs, auto const & outputs) {
    if (half2) model.infer_batch_half2(inputs,outputs);
    else model.infer_batch(inputs,outputs);
  };

  typename model_t<scalar>::InputView pattern_inputs("patterns",4,16);
  typename model_t<scalar>::OutputView pattern_outputs("pattern_outputs",1,16);
  auto inputs_host = Kokkos::create_mirror_view(pattern_inputs);
  for (int p = 0; p < 16; p++) for (int f = 0; f < 4; f++) inputs_host(f,p) = static_cast<scalar>(patterns[p * 4 + f]);
  Kokkos::deep_copy(pattern_inputs,inputs_host);
  infer(pattern_inputs,pattern_outputs);
  auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),pattern_outputs);
  int correct = 0, disagree = 0;
  double max_error = 0, sum_error = 0;
  for (int p = 0; p < 16; p++) {
    double const value = static_cast<double>(host(0,p));
    int const parity = int(patterns[p * 4] + patterns[p * 4 + 1] + patterns[p * 4 + 2] + patterns[p * 4 + 3]) % 2;
    correct += (value > 0) == (parity == 1);
    disagree += (value > 0) != (reference[p] > 0);
    max_error = std::max(max_error,std::abs(value - reference[p]));
    sum_error += std::abs(value - reference[p]);
  }
  std::fprintf(accuracy,"xor,%s,%s,%s,16,%.6f,%d,%.6e,%.6e,no\n", implementation, precision, device, correct / 16.0, disagree, max_error, sum_error / 16);
  std::printf("accuracy   %-23s  %s  %s  %d/16 correct  max |logit error| %.3e\n", implementation, precision, device, correct, max_error);

  for (int kind = 0; kind < (half2 ? 1 : 2); kind++) { //0: inference on random 4-bit inputs, 1: one automaton step
    int previous_n = 0;
    for (int k = 0; k <= max_log2; k++) {
      int const n = static_cast<int>(std::floor(std::pow(2.0,k / 2.0) + 0.5)); //n*n steps through roughly 2^k cells
      if (kind == 1 && n == previous_n) continue;
      previous_n = n;
      int const batch = kind == 0 ? 1 << k : n * n;
      typename model_t<scalar>::InputView inputs;
      typename model_t<scalar>::OutputView outputs;
      grid_t cur, next, exact;
      if (kind == 0) {
        inputs = typename model_t<scalar>::InputView("inputs",4,batch);
        outputs = typename model_t<scalar>::OutputView("outputs",1,batch);
        Kokkos::parallel_for("fill_inputs",range(0,batch),KOKKOS_LAMBDA(int b) {
          for (int f = 0; f < 4; f++) {
            std::uint64_t z = std::uint64_t(k) + 0x9e3779b97f4a7c15ull * (std::uint64_t(b) * 4 + f + 1); //splitmix64
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
            inputs(f,b) = (z ^ (z >> 31)) & 1u;
          }
        });
      } else {
        cur = grid_t("cur",n,n);
        next = grid_t("next",n,n);
        exact = grid_t("exact",n,n);
        Kokkos::parallel_for("fill_grid",range(0,batch),KOKKOS_LAMBDA(int c) {
          std::uint64_t z = std::uint64_t(k) + 0x9e3779b97f4a7c15ull * (std::uint64_t(c) + 1); //splitmix64
          z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
          z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
          cur(c / n,c % n) = (z ^ (z >> 31)) & 1u;
        });
        Kokkos::parallel_for("exact_step",range(0,batch),KOKKOS_LAMBDA(int c) {
          int const i = c / n, j = c % n;
          exact(i,j) = cur(i == 0 ? n - 1 : i - 1,j) ^ cur(i == n - 1 ? 0 : i + 1,j) ^
                       cur(i,j == n - 1 ? 0 : j + 1) ^ cur(i,j == 0 ? n - 1 : j - 1);
        });
      }
      auto const run = [&] {
        if (kind == 0) infer(inputs,outputs);
        else Kokkos::parallel_for("network_step",range(0,batch),network_step<scalar>{model,cur,next,n});
      };
      for (int w = 0; w < 3; w++) run();
      Kokkos::fence();
      Kokkos::Timer probe;
      run();
      Kokkos::fence();
      int const repeats = static_cast<int>(std::clamp(std::ceil(target_seconds / std::max(probe.seconds(),1e-9)),1.0,1e6));
      std::vector<double> samples;
      for (int t = 0; t < trials; t++) {
        Kokkos::Timer timer;
        for (int r = 0; r < repeats; r++) run();
        Kokkos::fence(); //gpu launches are asynchronous, so only a fence marks the end of the work
        samples.push_back(timer.seconds() / repeats);
      }
      std::sort(samples.begin(),samples.end());
      double const seconds = samples[trials / 2]; //median
      int wrong = 0;
      if (kind == 0) {
        Kokkos::parallel_reduce("check_inference",range(0,batch),KOKKOS_LAMBDA(int b, int & sum) {
          int parity = 0;
          for (int f = 0; f < 4; f++) parity ^= static_cast<int>(inputs(f,b));
          if ((outputs(0,b) > scalar(0) ? 1 : 0) != parity) sum++;
        },wrong);
      } else {
        Kokkos::parallel_reduce("check_automaton",range(0,batch),KOKKOS_LAMBDA(int c, int & sum) {
          if (next(c / n,c % n) != exact(c / n,c % n)) sum++;
        },wrong);
      }
      char const * const benchmark = kind == 0 ? "inference" : "automaton";
      char const * const name = kind == 0 ? implementation : "ponni infer_one";
      std::fprintf(timing,"xor,%s,%s,%s,%s,%d,%.6e,%.6e,%d\n", benchmark, name, precision, device, batch, seconds, seconds / batch * 1e9, wrong);
      std::printf("%-9s  %-23s  %s  %s  batch %9d  %10.3f ns/sample  wrong %d\n", benchmark, name, precision, device, batch, seconds / batch * 1e9, wrong);
    }
  }
}

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  std::string output_dir = ".";
  int max_log2 = 24;
  double target_seconds = 0.1;
  int trials = 5;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--output-dir"     && i+1 < argc) output_dir = argv[++i];
    else if (arg == "--max-log2"       && i+1 < argc) max_log2 = std::atoi(argv[++i]);
    else if (arg == "--target-seconds" && i+1 < argc) target_seconds = std::atof(argv[++i]);
    else if (arg == "--trials"         && i+1 < argc) trials = std::atoi(argv[++i]);
    else {
      std::printf("usage: %s [--output-dir DIR] [--max-log2 K] [--target-seconds S] [--trials T]\n", argv[0]);
      return 2;
    }
  }
  char const * const device = on_gpu ? "gpu" : "cpu";
  std::printf("execution space: %s (%s)\n", exec_space::name(), device);
  std::vector<double> patterns(16 * 4), reference(16);
  for (auto [name, values] : {std::pair{"/xor_inputs.f64",&patterns}, std::pair{"/xor_logits.f64",&reference}}) {
    std::ifstream stream(std::string(references_dir) + name,std::ios::binary);
    if (!stream.read(reinterpret_cast<char *>(values->data()),values->size() * sizeof(double)) || stream.peek() != EOF) {
      std::printf("cannot read %s%s (run make_references.py)\n", references_dir, name);
      return 1;
    }
  }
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
  std::FILE * accuracy = std::fopen((output_dir + "/accuracy_ponni_xor_" + device + ".csv").c_str(),"w");
  std::FILE * timing = std::fopen((output_dir + "/precision_ponni_xor_" + device + ".csv").c_str(),"w");
  if (!accuracy || !timing) {
    std::printf("cannot write into %s\n", output_dir.c_str());
    return 1;
  }
  std::fprintf(accuracy,"network,implementation,precision,device,samples,accuracy,disagree_vs_fp64,max_abs_error,mean_abs_error,tensor_cores\n");
  std::fprintf(timing,"network,benchmark,implementation,precision,device,batch,seconds_per_call,ns_per_sample,wrong\n");
  bench<double>(xor_generated_dir,false,patterns,reference,accuracy,timing,max_log2,target_seconds,trials);
  bench<float>(xor_generated_dir,false,patterns,reference,accuracy,timing,max_log2,target_seconds,trials);
  if (on_gpu) bench<float>(xor_generated_dir,true,patterns,reference,accuracy,timing,max_log2,target_seconds,trials); //fp16 on the cpu is only emulated
  std::fclose(accuracy);
  std::fclose(timing);
  std::printf("results in %s\n", output_dir.c_str());
  return 0;
}
