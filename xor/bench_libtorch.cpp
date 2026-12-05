#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
  std::string device_name = "cpu";
  std::string params = default_generated_dir "/torch_mlp.txt";
  std::string output = "libtorch.csv";
  int threads = 0, max_log2 = 24, trials = 5;
  double target_seconds = 0.1;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--device"         && i+1 < argc) device_name = argv[++i];
    else if (arg == "--threads"        && i+1 < argc) threads = std::atoi(argv[++i]);
    else if (arg == "--params"         && i+1 < argc) params = argv[++i];
    else if (arg == "--output"         && i+1 < argc) output = argv[++i];
    else if (arg == "--max-log2"       && i+1 < argc) max_log2 = std::atoi(argv[++i]);
    else if (arg == "--target-seconds" && i+1 < argc) target_seconds = std::atof(argv[++i]);
    else if (arg == "--trials"         && i+1 < argc) trials = std::atoi(argv[++i]);
    else {
      std::printf("usage: %s [--device cpu|cuda] [--threads N] [--params FILE] [--output FILE.csv] "
                  "[--max-log2 K] [--target-seconds S] [--trials T]\n", argv[0]);
      return 2;
    }
  }
  bool const gpu = device_name == "cuda";
  if ((!gpu && device_name != "cpu") || (gpu && !torch::cuda::is_available())) {
    std::printf("device must be cpu or cuda, and cuda must be available to use it\n");
    return 2;
  }
  if (threads > 0) torch::set_num_threads(threads);
  torch::Device const device(gpu ? torch::kCUDA : torch::kCPU);
  char const * const label = gpu ? "gpu" : "cpu";

  torch::nn::Sequential model; //"activation tanh", then for each layer: "linear out in", weights, biases
  std::ifstream stream(params);
  std::string word, activation;
  stream >> word >> activation;
  if (!stream || word != "activation" || activation != "tanh") {
    std::printf("cannot read %s\n", params.c_str());
    return 1;
  }
  std::getline(stream,word);
  for (int64_t out_features, in_features; stream >> word >> out_features >> in_features;) {
    std::getline(stream,word);
    if (model->size() > 0) model->push_back(torch::nn::Tanh());
    torch::nn::Linear linear(in_features,out_features);
    torch::NoGradGuard no_grad;
    for (auto * parameter : {&linear->weight, &linear->bias}) {
      std::string line;
      std::getline(stream,line);
      std::istringstream values(line);
      std::vector<float> data;
      for (float v; values >> v;) data.push_back(v);
      parameter->copy_(torch::tensor(data).reshape(parameter->sizes()));
    }
    model->push_back(linear);
  }
  model->eval();
  model->to(device);
  std::printf("libtorch on %s: %d cpu threads\n", label, torch::get_num_threads());

  c10::InferenceMode inference_mode;
  struct bench_case {
    char const * benchmark;
    int64_t samples;
    std::function<torch::Tensor()> run;
    std::function<int(torch::Tensor const &)> count_wrong;
  };
  std::vector<bench_case> cases;
  torch::manual_seed(0);
  for (int k = 0; k <= max_log2; k++) {
    auto const x = torch::randint(0,2,{int64_t(1) << k,4},torch::TensorOptions().device(device)).to(torch::kFloat32);
    cases.push_back({"inference",int64_t(1) << k,[&model,x] { return model->forward(x); },
                     [x](torch::Tensor const & out) { return out.squeeze(1).gt(0).ne(x.sum(1).remainder(2).gt(0.5)).sum().item<int>(); }});
  }
  int64_t previous_n = 0;
  for (int k = 0; k <= max_log2; k++) {
    int64_t const n = static_cast<int64_t>(std::floor(std::pow(2.0,k / 2.0) + 0.5)); //n*n steps through roughly 2^k cells, as in bench_ponni
    if (n == previous_n) continue;
    previous_n = n;
    auto const cur = torch::randint(0,2,{n,n},torch::TensorOptions().device(device).dtype(torch::kUInt8));
    auto const exact = cur.roll({1},{0}).bitwise_xor(cur.roll({-1},{0})).bitwise_xor(cur.roll({-1},{1})).bitwise_xor(cur.roll({1},{1}));
    cases.push_back({"automaton",n * n,[&model,cur] {
                       auto const inputs = torch::stack({cur.roll({1},{0}), cur.roll({-1},{0}), cur.roll({-1},{1}), cur.roll({1},{1})},-1); //n, s, e, w
                       return model->forward(inputs.reshape({-1,4}).to(torch::kFloat32)).reshape(cur.sizes()).gt(0).to(torch::kUInt8);
                     },
                     [exact](torch::Tensor const & out) { return out.ne(exact).sum().item<int>(); }});
  }

  auto const sync = [gpu] { if (gpu) torch::cuda::synchronize(); };
  auto const now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  std::ostringstream rows;
  int total_wrong = 0;
  for (auto const & c : cases) {
    for (int w = 0; w < 3; w++) c.run();
    sync();
    double start = now();
    c.run();
    sync();
    int const repeats = static_cast<int>(std::clamp(std::ceil(target_seconds / std::max(now() - start,1e-9)),1.0,1e6));
    std::vector<double> samples;
    for (int t = 0; t < trials; t++) {
      start = now();
      for (int r = 0; r < repeats; r++) c.run();
      sync(); //gpu launches are asynchronous, so only a synchronize marks the end of the work
      samples.push_back((now() - start) / repeats);
    }
    std::sort(samples.begin(),samples.end());
    double const seconds = samples[trials / 2];
    int const wrong = c.count_wrong(c.run());
    rows << c.benchmark << ",libtorch," << label << "," << c.samples << "," << seconds << "," << seconds / c.samples * 1e9 << "," << wrong << "\n";
    std::printf("%-9s  libtorch  %s  batch %9lld  %10.3f ns/sample  wrong %d\n",
                c.benchmark, label, static_cast<long long>(c.samples), seconds / c.samples * 1e9, wrong);
    total_wrong += wrong;
  }
  std::ofstream csv(output);
  csv << "benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,wrong\n" << rows.str();
  std::printf("%s (%d wrong answers in total), results in %s\n", total_wrong ? "FAIL" : "PASS", total_wrong, output.c_str());
  return total_wrong ? 1 : 0;
}
