#include <torch/torch.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <set>
#include <sstream>
#include <string>
#include <vector>

torch::Tensor read_bytes(std::string const & path, int64_t count) {
  std::ifstream stream(path,std::ios::binary);
  std::vector<uint8_t> bytes(count);
  if (!stream.read(reinterpret_cast<char *>(bytes.data()),count) || stream.peek() != EOF) {
    throw std::runtime_error("cannot read " + path + " (run train.py)");
  }
  return torch::from_blob(bytes.data(),{count},torch::kUInt8).clone();
}

int main(int argc, char ** argv) {
  std::string device_name = "cpu";
  std::string generated_dir = default_generated_dir;
  std::string output = "libtorch.csv";
  int threads = 0, max_log2 = 20, trials = 5;
  double target_seconds = 0.1;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--device"         && i+1 < argc) device_name = argv[++i];
    else if (arg == "--threads"        && i+1 < argc) threads = std::atoi(argv[++i]);
    else if (arg == "--generated-dir"  && i+1 < argc) generated_dir = argv[++i];
    else if (arg == "--output"         && i+1 < argc) output = argv[++i];
    else if (arg == "--max-log2"       && i+1 < argc) max_log2 = std::atoi(argv[++i]);
    else if (arg == "--target-seconds" && i+1 < argc) target_seconds = std::atof(argv[++i]);
    else if (arg == "--trials"         && i+1 < argc) trials = std::atoi(argv[++i]);
    else {
      std::printf("usage: %s [--device cpu|cuda] [--threads N] [--generated-dir DIR] [--output FILE.csv] "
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

  torch::nn::Sequential model; //"activation relu", then for each layer: "linear out in", weights, biases
  std::ifstream stream(generated_dir + "/torch_mlp.txt");
  std::string word, activation;
  stream >> word >> activation;
  if (!stream || word != "activation" || (activation != "relu" && activation != "tanh")) {
    std::printf("cannot read %s/torch_mlp.txt\n", generated_dir.c_str());
    return 1;
  }
  std::getline(stream,word);
  for (int64_t out_features, in_features; stream >> word >> out_features >> in_features;) {
    std::getline(stream,word);
    if (model->size() > 0) {
      if (activation == "relu") model->push_back(torch::nn::ReLU());
      else model->push_back(torch::nn::Tanh());
    }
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
  auto const test_images = read_bytes(generated_dir + "/test_images.u8",int64_t(10000) * 784).reshape({10000,784}).to(device);
  auto const truth = read_bytes(generated_dir + "/test_labels.u8",10000).to(device);
  auto const reference = read_bytes(generated_dir + "/reference_predictions.u8",10000).to(device);
  std::printf("libtorch on %s: %d cpu threads\n", label, torch::get_num_threads());
  std::set<int64_t> batches{10000};
  for (int k = 0; k <= max_log2; k++) batches.insert(int64_t(1) << k);

  c10::InferenceMode inference_mode;
  auto const sync = [gpu] { if (gpu) torch::cuda::synchronize(); };
  auto const now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  std::ostringstream rows;
  double worst = 0;
  for (std::string const benchmark : {"inference", "classify"}) {
    for (int64_t batch : batches) {
      auto const index = torch::arange(batch,torch::TensorOptions().device(device).dtype(torch::kInt64)).remainder(10000); //image b is test image b % 10000
      auto const images = test_images.index_select(0,index);
      auto const x = images.to(torch::kFloat32) / 255;
      std::function<torch::Tensor()> const run = benchmark == "inference"
        ? std::function<torch::Tensor()>([&] { return model->forward(x); })
        : std::function<torch::Tensor()>([&] { return model->forward(images.to(torch::kFloat32) / 255).argmax(1).to(torch::kUInt8); });
      for (int w = 0; w < 3; w++) run();
      sync();
      double start = now();
      run();
      sync();
      int const repeats = static_cast<int>(std::clamp(std::ceil(target_seconds / std::max(now() - start,1e-9)),1.0,1e6));
      std::vector<double> samples;
      for (int t = 0; t < trials; t++) {
        start = now();
        for (int r = 0; r < repeats; r++) run();
        sync(); //gpu launches are asynchronous, so only a synchronize marks the end of the work
        samples.push_back((now() - start) / repeats);
      }
      std::sort(samples.begin(),samples.end());
      double const seconds = samples[trials / 2];
      auto const predictions = benchmark == "inference" ? run().argmax(1).to(torch::kUInt8) : run();
      int const disagree = predictions.ne(reference.index_select(0,index)).sum().item<int>();
      int const correct = predictions.eq(truth.index_select(0,index)).sum().item<int>();
      worst = std::max(worst,double(disagree) / batch);
      rows << benchmark << ",libtorch," << label << "," << batch << "," << seconds << "," << seconds / batch * 1e9 << "," << disagree << "," << correct << "\n";
      std::printf("%-9s  libtorch  %s  batch %8lld  %12.3f ns/image  disagree %d  accuracy %.4f\n",
                  benchmark.c_str(), label, static_cast<long long>(batch), seconds / batch * 1e9, disagree, double(correct) / batch);
    }
  }
  std::ofstream csv(output);
  csv << "benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,disagree,correct\n" << rows.str();
  bool const ok = worst <= 0.001; //a few near-tie images can flip with a different summation order; more means a bug
  std::printf("%s (at most %.4f%% of images disagree with the reference at any size), results in %s\n", ok ? "PASS" : "FAIL", 100 * worst, output.c_str());
  return ok ? 0 : 1;
}
