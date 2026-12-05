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

using model_t = ponni::generated::Xor4Model<float>;
using exec_space = model_t::execution_space;
using grid_t = Kokkos::View<std::uint8_t**,Kokkos::LayoutRight,model_t::memory_space>;
using range = Kokkos::RangePolicy<exec_space>;

template <class fn_t>
double seconds_per_call(fn_t const & fn, double target_seconds, int trials) {
  for (int w = 0; w < 3; w++) fn();
  Kokkos::fence();
  Kokkos::Timer probe;
  fn();
  Kokkos::fence();
  double const once = std::max(probe.seconds(),1e-9);
  int const repeats = static_cast<int>(std::clamp(std::ceil(target_seconds / once),1.0,1e6));
  std::vector<double> samples;
  for (int t = 0; t < trials; t++) {
    Kokkos::Timer timer;
    for (int r = 0; r < repeats; r++) fn();
    Kokkos::fence(); //gpu launches are asynchronous, so only a fence marks the end of the work
    samples.push_back(timer.seconds() / repeats);
  }
  std::sort(samples.begin(),samples.end());
  return samples[trials / 2];
}

void record(std::FILE * csv, char const * benchmark, char const * implementation, char const * device,
            int batch, double seconds, int wrong) {
  std::fprintf(csv,"%s,%s,%s,%d,%.6e,%.6e,%d\n", benchmark, implementation, device, batch, seconds, seconds / batch * 1e9, wrong);
  std::printf("%-9s  %-17s  %s  batch %9d  %10.3f ns/sample  wrong %d\n",
              benchmark, implementation, device, batch, seconds / batch * 1e9, wrong);
}

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  std::string output = "ponni.csv";
  std::string generated_dir = default_generated_dir;
  int max_log2 = 24;
  double target_seconds = 0.1;
  int trials = 5;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--output"         && i+1 < argc) output = argv[++i];
    else if (arg == "--generated-dir"  && i+1 < argc) generated_dir = argv[++i];
    else if (arg == "--max-log2"       && i+1 < argc) max_log2 = std::atoi(argv[++i]);
    else if (arg == "--target-seconds" && i+1 < argc) target_seconds = std::atof(argv[++i]);
    else if (arg == "--trials"         && i+1 < argc) trials = std::atoi(argv[++i]);
    else {
      std::printf("usage: %s [--output FILE.csv] [--max-log2 K] [--target-seconds S] [--trials T] [--generated-dir DIR]\n", argv[0]);
      return 2;
    }
  }
  if (max_log2 < 0 || max_log2 > 30 || trials < 1 || target_seconds <= 0) {
    std::printf("need 0 <= max-log2 <= 30, trials >= 1, and target-seconds > 0\n");
    return 2;
  }
  char const * const device = std::is_same_v<model_t::memory_space,Kokkos::HostSpace> ? "cpu" : "gpu";
  std::printf("execution space: %s (%s)\n", exec_space::name(), device);
  model_t model;
  std::string error;
  if (!model.load_weights(generated_dir + "/weights.ponni",&error)) {
    std::printf("cannot load %s/weights.ponni: %s\n", generated_dir.c_str(), error.c_str());
    return 1;
  }

  //compare infer_batch with the pytorch outputs that train.py saved
  std::string const reference = generated_dir + "/xor4_reference.txt";
  std::ifstream stream(reference);
  int num_cases = 0, num_inputs = 0, num_outputs = 0, failures = 0, total = 0;
  float max_error = 0;
  if (!(stream >> num_cases >> num_inputs >> num_outputs) || num_inputs != model_t::num_inputs || num_outputs != model_t::num_outputs) {
    std::printf("reference: cannot read %s\n", reference.c_str());
    return 1;
  }
  for (int icase = 0; icase < num_cases; icase++) {
    int batch = 0;
    stream >> batch;
    model_t::InputView inputs("reference_inputs",num_inputs,batch);
    model_t::OutputView outputs("reference_outputs",num_outputs,batch);
    auto inputs_host = Kokkos::create_mirror_view(inputs);
    Kokkos::View<float**,Kokkos::LayoutRight,Kokkos::HostSpace> expected("expected",num_outputs,batch);
    for (int i = 0; i < num_inputs; i++) for (int b = 0; b < batch; b++) stream >> inputs_host(i,b);
    for (int i = 0; i < num_outputs; i++) for (int b = 0; b < batch; b++) stream >> expected(i,b);
    if (!stream) {
      std::printf("reference: %s is truncated\n", reference.c_str());
      return 1;
    }
    Kokkos::deep_copy(inputs,inputs_host);
    model.infer_batch(inputs,outputs);
    auto const outputs_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),outputs);
    for (int i = 0; i < num_outputs; i++) {
      for (int b = 0; b < batch; b++) {
        float const e = Kokkos::abs(outputs_host(i,b) - expected(i,b));
        max_error = Kokkos::max(max_error,e);
        if (e > 1e-5f + 1e-5f * Kokkos::abs(expected(i,b))) failures++;
        total++;
      }
    }
  }
  std::printf("reference: %d/%d pytorch outputs match (max |error| %.2e)  %s\n", total - failures, total, max_error, failures ? "FAIL" : "ok");
  if (failures) return 1;

  std::FILE * csv = std::fopen(output.c_str(),"w");
  if (!csv) {
    std::printf("cannot write %s\n", output.c_str());
    return 1;
  }
  std::fprintf(csv,"benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,wrong\n");
  int total_wrong = 0;
  for (int k = 0; k <= max_log2; k++) {
    int const batch = 1 << k;
    model_t::InputView inputs("inputs",model_t::num_inputs,batch);
    model_t::OutputView outputs("outputs",model_t::num_outputs,batch);
    Kokkos::parallel_for("fill_inputs",range(0,batch),KOKKOS_LAMBDA(int b) {
      for (int f = 0; f < model_t::num_inputs; f++) {
        std::uint64_t z = std::uint64_t(k) + 0x9e3779b97f4a7c15ull * (std::uint64_t(b) * model_t::num_inputs + f + 1); //splitmix64
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        inputs(f,b) = (z ^ (z >> 31)) & 1u;
      }
    });

    double const batch_seconds = seconds_per_call([&] { model.infer_batch(inputs,outputs); },target_seconds,trials);
    int batch_wrong = 0;
    Kokkos::parallel_reduce("check_infer_batch",range(0,batch),KOKKOS_LAMBDA(int b, int & sum) {
      int parity = 0;
      for (int f = 0; f < model_t::num_inputs; f++) parity ^= static_cast<int>(inputs(f,b));
      if ((outputs(0,b) > 0.f ? 1 : 0) != parity) sum++;
    },batch_wrong);

    Kokkos::deep_copy(outputs,0.f);
    double const one_seconds = seconds_per_call([&] {
      Kokkos::parallel_for("infer_one_batch",range(0,batch),KOKKOS_LAMBDA(int b) { //the same loop infer_batch generates
        ponni::SArray<float,model_t::num_inputs> sample_inputs;
        ponni::SArray<float,model_t::num_outputs> sample_outputs;
        for (int f = 0; f < model_t::num_inputs; f++) sample_inputs(f) = inputs(f,b);
        model.infer_one(sample_inputs,sample_outputs);
        outputs(0,b) = sample_outputs(0);
      });
    },target_seconds,trials);
    int one_wrong = 0;
    Kokkos::parallel_reduce("check_infer_one",range(0,batch),KOKKOS_LAMBDA(int b, int & sum) {
      int parity = 0;
      for (int f = 0; f < model_t::num_inputs; f++) parity ^= static_cast<int>(inputs(f,b));
      if ((outputs(0,b) > 0.f ? 1 : 0) != parity) sum++;
    },one_wrong);

    record(csv,"inference","ponni infer_batch",device,batch,batch_seconds,batch_wrong);
    record(csv,"inference","ponni infer_one",device,batch,one_seconds,one_wrong);
    total_wrong += batch_wrong + one_wrong;
  }

  int previous_n = 0;
  for (int k = 0; k <= max_log2; k++) {
    int const n = static_cast<int>(std::floor(std::pow(2.0,k / 2.0) + 0.5)); //n*n steps through roughly 2^k cells
    if (n == previous_n) continue;
    previous_n = n;
    int const cells = n * n;
    grid_t cur("cur",n,n), next("next",n,n), exact("exact",n,n);
    Kokkos::parallel_for("fill_random",range(0,cells),KOKKOS_LAMBDA(int c) {
      std::uint64_t z = std::uint64_t(k) + 0x9e3779b97f4a7c15ull * (std::uint64_t(c) + 1); //splitmix64
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      cur(c / n,c % n) = (z ^ (z >> 31)) & 1u;
    });
    Kokkos::parallel_for("exact_step",range(0,cells),KOKKOS_LAMBDA(int c) {
      int const i = c / n, j = c % n;
      exact(i,j) = cur(i == 0 ? n - 1 : i - 1,j) ^ cur(i == n - 1 ? 0 : i + 1,j) ^
                   cur(i,j == n - 1 ? 0 : j + 1) ^ cur(i,j == 0 ? n - 1 : j - 1);
    });
    double const seconds = seconds_per_call([&] {
      Kokkos::parallel_for("network_step",range(0,cells),KOKKOS_LAMBDA(int c) { //neighbors, network and threshold in one kernel
        int const i = c / n, j = c % n;
        ponni::SArray<float,model_t::num_inputs> inputs;
        ponni::SArray<float,model_t::num_outputs> outputs;
        inputs(0) = cur(i == 0 ? n - 1 : i - 1,j); //north, south, east, west, with wrapped edges
        inputs(1) = cur(i == n - 1 ? 0 : i + 1,j);
        inputs(2) = cur(i,j == n - 1 ? 0 : j + 1);
        inputs(3) = cur(i,j == 0 ? n - 1 : j - 1);
        model.infer_one(inputs,outputs);
        next(i,j) = outputs(0) > 0.f ? 1 : 0;
      });
    },target_seconds,trials);
    int wrong = 0;
    Kokkos::parallel_reduce("count_differences",range(0,cells),KOKKOS_LAMBDA(int c, int & sum) {
      if (next(c / n,c % n) != exact(c / n,c % n)) sum++;
    },wrong);
    record(csv,"automaton","ponni infer_one",device,cells,seconds,wrong);
    total_wrong += wrong;
  }
  std::fclose(csv);
  std::printf("%s (%d wrong answers in total), results in %s\n", total_wrong ? "FAIL" : "PASS", total_wrong, output.c_str());
  return total_wrong ? 1 : 0;
}
