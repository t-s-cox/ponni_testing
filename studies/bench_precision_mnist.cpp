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

template <class scalar> using model_t = ponni::generated::MnistModel<scalar>;
using exec_space = model_t<float>::execution_space;
using mem_space = model_t<float>::memory_space;
using pixels_t = Kokkos::View<std::uint8_t**,Kokkos::LayoutRight,mem_space>; //(784, images): feature-major, as ponni
using labels_t = Kokkos::View<std::uint8_t*,mem_space>;
using range = Kokkos::RangePolicy<exec_space>;
bool constexpr on_gpu = !std::is_same_v<mem_space,Kokkos::HostSpace>;
int constexpr num_test = 10000;

template <class scalar>
struct classify_step { //named, so kernel_resources.py and ncu can find this kernel
  model_t<scalar> model;
  pixels_t images;
  labels_t predictions;
  KOKKOS_INLINE_FUNCTION void operator()(int b) const {
    ponni::SArray<scalar,784> inputs;
    ponni::SArray<scalar,10> outputs;
    for (int p = 0; p < 784; p++) inputs(p) = static_cast<scalar>(images(p,b)) / scalar(255); //the training scaling
    model.infer_one(inputs,outputs);
    int best = 0;
    for (int i = 1; i < 10; i++) if (outputs(i) > outputs(best)) best = i;
    predictions(b) = best;
  }
};

template <class scalar>
void bench(bool half2, pixels_t const & test_pixels, labels_t const & truth, labels_t const & reference, //half2: fp16, two images per __half2
           std::vector<double> const & reference_logits, std::vector<int> const & batches,
           std::FILE * accuracy, std::FILE * timing, double target_seconds, int trials) {
  char const * const device = on_gpu ? "gpu" : "cpu";
  char const * const implementation = half2 ? "ponni infer_batch_half2" : "ponni infer_batch";
  char const * const precision = half2 ? "fp16" : std::is_same_v<scalar,double> ? "fp64" : "fp32";
  model_t<scalar> model;
  std::string error;
  if (!model.load_weights(std::string(mnist_generated_dir) + "/weights.ponni",&error)) {
    std::printf("cannot load %s/weights.ponni: %s\n", mnist_generated_dir, error.c_str());
    std::exit(1);
  }

  for (int kind = 0; kind < (half2 ? 2 : 3); kind++) { //0: accuracy on the 10,000 test images, 1: inference sweep, 2: classify sweep
    for (int batch : kind == 0 ? std::vector<int>{num_test} : batches) {
      typename model_t<scalar>::InputView inputs;
      typename model_t<scalar>::OutputView outputs;
      pixels_t images;
      labels_t predictions("predictions",batch);
      if (kind < 2) {
        inputs = typename model_t<scalar>::InputView("inputs",784,batch);
        outputs = typename model_t<scalar>::OutputView("outputs",10,batch);
        Kokkos::parallel_for("normalize",range(0,batch),KOKKOS_LAMBDA(int b) { //image b is test image b % 10000
          for (int p = 0; p < 784; p++) inputs(p,b) = static_cast<scalar>(test_pixels(p,b % num_test)) / scalar(255);
        });
      } else {
        images = pixels_t("images",784,batch);
        Kokkos::parallel_for("fill_images",range(0,batch),KOKKOS_LAMBDA(int b) {
          for (int p = 0; p < 784; p++) images(p,b) = test_pixels(p,b % num_test);
        });
      }
      auto const run = [&] {
        if (kind < 2 && half2) model.infer_batch_half2(inputs,outputs);
        else if (kind < 2) model.infer_batch(inputs,outputs);
        else Kokkos::parallel_for("classify_step",range(0,batch),classify_step<scalar>{model,images,predictions});
      };
      double seconds = 0;
      if (kind > 0) {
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
        seconds = samples[trials / 2]; //median
      } else {
        run();
      }
      if (kind < 2) {
        Kokkos::parallel_for("predict",range(0,batch),KOKKOS_LAMBDA(int b) {
          int best = 0;
          for (int i = 1; i < 10; i++) if (outputs(i,b) > outputs(best,b)) best = i;
          predictions(b) = best;
        });
      }
      int disagree = 0, correct = 0; //against the float64 reference and the true digit
      Kokkos::parallel_reduce("score",range(0,batch),KOKKOS_LAMBDA(int b, int & d, int & c) {
        if (predictions(b) != reference(b % num_test)) d++;
        if (predictions(b) == truth(b % num_test)) c++;
      },disagree,correct);
      if (kind == 0) {
        auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),outputs);
        double max_error = 0, sum_error = 0;
        for (int b = 0; b < num_test; b++) {
          for (int c = 0; c < 10; c++) {
            double const e = std::abs(static_cast<double>(host(c,b)) - reference_logits[std::size_t(b) * 10 + c]);
            max_error = std::max(max_error,e);
            sum_error += e;
          }
        }
        std::fprintf(accuracy,"mnist,%s,%s,%s,%d,%.6f,%d,%.6e,%.6e,no\n", implementation, precision, device, num_test,
                     double(correct) / num_test, disagree, max_error, sum_error / (double(num_test) * 10));
        std::printf("accuracy   %-23s  %s  %s  test accuracy %.4f  differs from fp64 %d  max |logit error| %.3e\n",
                    implementation, precision, device, double(correct) / num_test, disagree, max_error);
        continue;
      }
      char const * const benchmark = kind == 1 ? "inference" : "classify";
      char const * const name = kind == 1 ? implementation : "ponni infer_one";
      std::fprintf(timing,"mnist,%s,%s,%s,%s,%d,%.6e,%.6e,%d\n", benchmark, name, precision, device, batch, seconds, seconds / batch * 1e9, disagree);
      std::printf("%-9s  %-23s  %s  %s  batch %8d  %12.3f ns/image  differs from fp64 %d\n",
                  benchmark, name, precision, device, batch, seconds / batch * 1e9, disagree);
    }
  }
}

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  std::string output_dir = ".";
  int max_log2 = 20;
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

  std::vector<std::uint8_t> images_bytes(std::size_t(num_test) * 784), labels_bytes(num_test), reference_bytes(num_test);
  std::vector<double> reference_logits(std::size_t(num_test) * 10);
  std::string const generated = mnist_generated_dir, references = references_dir;
  for (auto [path, data, size] : {std::tuple{generated + "/test_images.u8",(char *)images_bytes.data(),images_bytes.size()},
                                  std::tuple{generated + "/test_labels.u8",(char *)labels_bytes.data(),labels_bytes.size()},
                                  std::tuple{references + "/mnist_predictions.u8",(char *)reference_bytes.data(),reference_bytes.size()},
                                  std::tuple{references + "/mnist_logits.f64",(char *)reference_logits.data(),reference_logits.size() * sizeof(double)}}) {
    std::ifstream stream(path,std::ios::binary);
    if (!stream.read(data,size) || stream.peek() != EOF) {
      std::printf("cannot read %s (run ../mnist/train.py and make_references.py)\n", path.c_str());
      return 1;
    }
  }
  pixels_t test_pixels("test_pixels",784,num_test);
  labels_t truth("truth",num_test), reference("reference",num_test);
  auto pixels_host = Kokkos::create_mirror_view(test_pixels);
  auto truth_host = Kokkos::create_mirror_view(truth);
  auto reference_host = Kokkos::create_mirror_view(reference);
  for (int image = 0; image < num_test; image++) {
    for (int p = 0; p < 784; p++) pixels_host(p,image) = images_bytes[std::size_t(image) * 784 + p]; //files hold one image per row
    truth_host(image) = labels_bytes[image];
    reference_host(image) = reference_bytes[image];
  }
  Kokkos::deep_copy(test_pixels,pixels_host);
  Kokkos::deep_copy(truth,truth_host);
  Kokkos::deep_copy(reference,reference_host);
  std::vector<int> batches{num_test};
  for (int k = 0; k <= max_log2; k++) batches.push_back(1 << k);
  std::sort(batches.begin(),batches.end());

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
  std::FILE * accuracy = std::fopen((output_dir + "/accuracy_ponni_mnist_" + device + ".csv").c_str(),"w");
  std::FILE * timing = std::fopen((output_dir + "/precision_ponni_mnist_" + device + ".csv").c_str(),"w");
  if (!accuracy || !timing) {
    std::printf("cannot write into %s\n", output_dir.c_str());
    return 1;
  }
  std::fprintf(accuracy,"network,implementation,precision,device,samples,accuracy,disagree_vs_fp64,max_abs_error,mean_abs_error,tensor_cores\n");
  std::fprintf(timing,"network,benchmark,implementation,precision,device,batch,seconds_per_call,ns_per_sample,wrong\n");
  bench<double>(false,test_pixels,truth,reference,reference_logits,batches,accuracy,timing,target_seconds,trials);
  bench<float>(false,test_pixels,truth,reference,reference_logits,batches,accuracy,timing,target_seconds,trials);
  if (on_gpu) bench<float>(true,test_pixels,truth,reference,reference_logits,batches,accuracy,timing,target_seconds,trials); //fp16 on the cpu is only emulated
  std::fclose(accuracy);
  std::fclose(timing);
  std::printf("results in %s\n", output_dir.c_str());
  return 0;
}
