#include "MnistModel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <type_traits>
#include <vector>

using model_t = ponni::generated::MnistModel<float>;
using exec_space = model_t::execution_space;
using pixels_t = Kokkos::View<std::uint8_t**,Kokkos::LayoutRight,model_t::memory_space>; //(784, images): feature-major, as ponni
using labels_t = Kokkos::View<std::uint8_t*,model_t::memory_space>;
using range = Kokkos::RangePolicy<exec_space>;
int constexpr num_test = 10000;

struct classify_step { //named, so ncu can select this kernel by name
  model_t model;
  pixels_t images;
  labels_t predictions;
  KOKKOS_INLINE_FUNCTION void operator()(int b) const {
    ponni::SArray<float,model_t::num_inputs> sample_inputs;
    ponni::SArray<float,model_t::num_outputs> sample_outputs;
    for (int p = 0; p < model_t::num_inputs; p++) sample_inputs(p) = images(p,b) / 255.f; //the training scaling
    model.infer_one(sample_inputs,sample_outputs);
    int best = 0;
    for (int i = 1; i < model_t::num_outputs; i++) if (sample_outputs(i) > sample_outputs(best)) best = i;
    predictions(b) = best;
  }
};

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

void score(labels_t const & predictions, labels_t const & reference, labels_t const & truth, int & disagree, int & correct) { //against pytorch and the true digit
  disagree = 0;
  correct = 0;
  Kokkos::parallel_reduce("score",range(0,predictions.extent_int(0)),KOKKOS_LAMBDA(int b, int & d, int & c) {
    if (predictions(b) != reference(b % num_test)) d++;
    if (predictions(b) == truth(b % num_test)) c++;
  },disagree,correct);
}

void record(std::FILE * csv, char const * benchmark, char const * implementation, char const * device,
            int batch, double seconds, int disagree, int correct) {
  std::fprintf(csv,"%s,%s,%s,%d,%.6e,%.6e,%d,%d\n", benchmark, implementation, device, batch, seconds, seconds / batch * 1e9, disagree, correct);
  std::printf("%-9s  %-17s  %s  batch %8d  %12.3f ns/image  disagree %d  accuracy %.4f\n",
              benchmark, implementation, device, batch, seconds / batch * 1e9, disagree, double(correct) / batch);
}

bool read_bytes(std::string const & path, std::vector<std::uint8_t> & bytes, std::size_t size) {
  std::ifstream stream(path,std::ios::binary);
  bytes.resize(size);
  return stream.read(reinterpret_cast<char *>(bytes.data()),size) && stream.peek() == EOF;
}

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  std::string output = "ponni.csv";
  std::string generated_dir = default_generated_dir;
  int max_log2 = 20;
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
  if (max_log2 < 0 || max_log2 > 22 || trials < 1 || target_seconds <= 0) { //(784, 2^22) floats is already 13 GB
    std::printf("need 0 <= max-log2 <= 22, trials >= 1, and target-seconds > 0\n");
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
  std::string const reference_path = generated_dir + "/mnist_reference.txt";
  std::ifstream stream(reference_path);
  int num_cases = 0, num_inputs = 0, num_outputs = 0, failures = 0, total = 0;
  float max_error = 0;
  if (!(stream >> num_cases >> num_inputs >> num_outputs) || num_inputs != model_t::num_inputs || num_outputs != model_t::num_outputs) {
    std::printf("reference: cannot read %s\n", reference_path.c_str());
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
      std::printf("reference: %s is truncated\n", reference_path.c_str());
      return 1;
    }
    Kokkos::deep_copy(inputs,inputs_host);
    model.infer_batch(inputs,outputs);
    auto const outputs_host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),outputs);
    for (int i = 0; i < num_outputs; i++) {
      for (int b = 0; b < batch; b++) {
        float const e = Kokkos::abs(outputs_host(i,b) - expected(i,b));
        max_error = Kokkos::max(max_error,e);
        if (e > 1e-4f + 1e-4f * Kokkos::abs(expected(i,b))) failures++; //784-term sums in a different order than pytorch
        total++;
      }
    }
  }
  std::printf("reference: %d/%d pytorch outputs match (max |error| %.2e)  %s\n", total - failures, total, max_error, failures ? "FAIL" : "ok");
  if (failures) return 1;

  std::vector<std::uint8_t> images_bytes, labels_bytes, reference_bytes;
  if (!read_bytes(generated_dir + "/test_images.u8",images_bytes,std::size_t(num_test) * model_t::num_inputs) ||
      !read_bytes(generated_dir + "/test_labels.u8",labels_bytes,num_test) ||
      !read_bytes(generated_dir + "/reference_predictions.u8",reference_bytes,num_test)) {
    std::printf("cannot read the test set in %s (run train.py)\n", generated_dir.c_str());
    return 1;
  }
  pixels_t test_pixels("test_pixels",model_t::num_inputs,num_test);
  labels_t truth("truth",num_test), reference("reference",num_test);
  auto pixels_host = Kokkos::create_mirror_view(test_pixels);
  auto truth_host = Kokkos::create_mirror_view(truth);
  auto reference_host = Kokkos::create_mirror_view(reference);
  for (int image = 0; image < num_test; image++) {
    for (int p = 0; p < model_t::num_inputs; p++) pixels_host(p,image) = images_bytes[std::size_t(image) * model_t::num_inputs + p]; //files hold one image per row
    truth_host(image) = labels_bytes[image];
    reference_host(image) = reference_bytes[image];
  }
  Kokkos::deep_copy(test_pixels,pixels_host);
  Kokkos::deep_copy(truth,truth_host);
  Kokkos::deep_copy(reference,reference_host);
  std::vector<int> batches{num_test};
  for (int k = 0; k <= max_log2; k++) batches.push_back(1 << k);
  std::sort(batches.begin(),batches.end());

  std::FILE * csv = std::fopen(output.c_str(),"w");
  if (!csv) {
    std::printf("cannot write %s\n", output.c_str());
    return 1;
  }
  std::fprintf(csv,"benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,disagree,correct\n");
  double worst = 0;
  for (int batch : batches) { //inference: infer_batch and our own infer_one kernel on normalized test images
    model_t::InputView inputs("inputs",model_t::num_inputs,batch);
    model_t::OutputView outputs("outputs",model_t::num_outputs,batch);
    labels_t predictions("predictions",batch);
    Kokkos::parallel_for("fill_inputs",range(0,batch),KOKKOS_LAMBDA(int b) {
      for (int p = 0; p < model_t::num_inputs; p++) inputs(p,b) = test_pixels(p,b % num_test) / 255.f;
    });
    int disagree = 0, correct = 0;

    double const batch_seconds = seconds_per_call([&] { model.infer_batch(inputs,outputs); },target_seconds,trials);
    Kokkos::parallel_for("predict_infer_batch",range(0,batch),KOKKOS_LAMBDA(int b) {
      int best = 0;
      for (int i = 1; i < model_t::num_outputs; i++) if (outputs(i,b) > outputs(best,b)) best = i;
      predictions(b) = best;
    });
    score(predictions,reference,truth,disagree,correct);
    record(csv,"inference","ponni infer_batch",device,batch,batch_seconds,disagree,correct);
    worst = std::max(worst,double(disagree) / batch);

    Kokkos::deep_copy(outputs,0.f);
    double const one_seconds = seconds_per_call([&] {
      Kokkos::parallel_for("infer_one_batch",range(0,batch),KOKKOS_LAMBDA(int b) { //the same loop infer_batch generates
        ponni::SArray<float,model_t::num_inputs> sample_inputs;
        ponni::SArray<float,model_t::num_outputs> sample_outputs;
        for (int p = 0; p < model_t::num_inputs; p++) sample_inputs(p) = inputs(p,b);
        model.infer_one(sample_inputs,sample_outputs);
        for (int i = 0; i < model_t::num_outputs; i++) outputs(i,b) = sample_outputs(i);
      });
    },target_seconds,trials);
    Kokkos::parallel_for("predict_infer_one",range(0,batch),KOKKOS_LAMBDA(int b) {
      int best = 0;
      for (int i = 1; i < model_t::num_outputs; i++) if (outputs(i,b) > outputs(best,b)) best = i;
      predictions(b) = best;
    });
    score(predictions,reference,truth,disagree,correct);
    record(csv,"inference","ponni infer_one",device,batch,one_seconds,disagree,correct);
    worst = std::max(worst,double(disagree) / batch);
  }
  for (int batch : batches) { //classify: raw pixels in, predicted digits out, in one kernel
    pixels_t images("images",model_t::num_inputs,batch);
    labels_t predictions("predictions",batch);
    Kokkos::parallel_for("fill_images",range(0,batch),KOKKOS_LAMBDA(int b) {
      for (int p = 0; p < model_t::num_inputs; p++) images(p,b) = test_pixels(p,b % num_test);
    });
    double const seconds = seconds_per_call([&] {
      Kokkos::parallel_for("classify_step",range(0,batch),classify_step{model,images,predictions});
    },target_seconds,trials);
    int disagree = 0, correct = 0;
    score(predictions,reference,truth,disagree,correct);
    record(csv,"classify","ponni infer_one",device,batch,seconds,disagree,correct);
    worst = std::max(worst,double(disagree) / batch);
  }
  std::fclose(csv);
  bool const ok = worst <= 0.001; //a few near-tie images can flip with a different summation order; more means a bug
  std::printf("%s (at most %.4f%% of images disagree with pytorch at any size), results in %s\n", ok ? "PASS" : "FAIL", 100 * worst, output.c_str());
  return ok ? 0 : 1;
}
