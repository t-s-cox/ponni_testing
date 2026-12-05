#include "Xor4Model.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <utility>

using model_t = ponni::generated::Xor4Model<float>;
using exec_space = model_t::execution_space;
using grid_t = Kokkos::View<std::uint8_t**,Kokkos::LayoutRight,model_t::memory_space>;
using range = Kokkos::RangePolicy<exec_space>;

struct network_step { //named functors, so ncu can select these kernels by name
  model_t model;
  grid_t cur, next;
  int n;
  KOKKOS_INLINE_FUNCTION void operator()(int k) const {
    int const i = k / n, j = k % n;
    ponni::SArray<float,model_t::num_inputs> inputs;
    ponni::SArray<float,model_t::num_outputs> outputs;
    inputs(0) = cur(i == 0 ? n - 1 : i - 1,j); //north, south, east, west, with wrapped edges
    inputs(1) = cur(i == n - 1 ? 0 : i + 1,j);
    inputs(2) = cur(i,j == n - 1 ? 0 : j + 1);
    inputs(3) = cur(i,j == 0 ? n - 1 : j - 1);
    model.infer_one(inputs,outputs);
    next(i,j) = outputs(0) > 0.f ? 1 : 0;
  }
};

struct exact_step {
  grid_t cur, next;
  int n;
  KOKKOS_INLINE_FUNCTION void operator()(int k) const {
    int const i = k / n, j = k % n;
    next(i,j) = cur(i == 0 ? n - 1 : i - 1,j) ^ cur(i == n - 1 ? 0 : i + 1,j) ^
                cur(i,j == n - 1 ? 0 : j + 1) ^ cur(i,j == 0 ? n - 1 : j - 1);
  }
};

int main(int argc, char ** argv) {
  Kokkos::ScopeGuard guard(argc,argv);
  int n = 4000; //not a power of two: with wrapped edges, those sizes die out within n/2 steps
  int steps = 100;
  std::string init = "random";
  std::uint64_t seed = 12345;
  std::string image;
  std::string generated_dir = default_generated_dir;
  for (int i = 1; i < argc; i++) {
    std::string const arg = argv[i];
    if      (arg == "--n"             && i+1 < argc) n = std::atoi(argv[++i]);
    else if (arg == "--steps"         && i+1 < argc) steps = std::atoi(argv[++i]);
    else if (arg == "--init"          && i+1 < argc) init = argv[++i];
    else if (arg == "--seed"          && i+1 < argc) seed = std::strtoull(argv[++i],nullptr,10);
    else if (arg == "--image"         && i+1 < argc) image = argv[++i];
    else if (arg == "--generated-dir" && i+1 < argc) generated_dir = argv[++i];
    else {
      std::printf("usage: %s [--n N] [--steps T] [--init random|pattern] [--seed S] [--image FILE.pgm] "
                  "[--generated-dir DIR]\n", argv[0]);
      return 2;
    }
  }
  if (n < 8 || n > 46340 || steps < 1 || (init != "random" && init != "pattern")) { //n*n must fit a 32-bit index
    std::printf("need 8 <= n <= 46340, steps >= 1, and --init random or pattern\n");
    return 2;
  }
  int const cells = n * n;
  std::printf("execution space: %s\n", exec_space::name());
  model_t model;
  std::string error;
  if (!model.load_weights(generated_dir + "/weights.ponni",&error)) {
    std::printf("cannot load %s/weights.ponni: %s\n", generated_dir.c_str(), error.c_str());
    return 1;
  }

  grid_t start("start",n,n);
  if (init == "random") {
    Kokkos::parallel_for("initialize_random",range(0,cells),KOKKOS_LAMBDA(int k) {
      std::uint64_t z = seed + 0x9e3779b97f4a7c15ull * (std::uint64_t(k) + 1); //splitmix64: the same bits on all backends
      z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
      z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
      start(k / n,k % n) = (z ^ (z >> 31)) & 1u;
    });
  } else {
    char const * const glyph[] = {"#####", "#....", "####.", "#....", "#...."}; //asymmetric, so each copy shows how it moved
    auto host = Kokkos::create_mirror_view(start);
    Kokkos::deep_copy(host,0);
    for (int r = 0; r < 5; r++) {
      for (int c = 0; c < 5; c++) host(n / 2 - 2 + r,n / 2 - 2 + c) = glyph[r][c] == '#';
    }
    Kokkos::deep_copy(start,host);
  }

  grid_t net_cur("net_cur",n,n), net_next("net_next",n,n), exact_cur("exact_cur",n,n), exact_next("exact_next",n,n);
  Kokkos::deep_copy(net_cur,start);
  Kokkos::deep_copy(exact_cur,start);
  int initial_live = 0, final_live = 0, first_bad_step = 0, worst = 0;
  Kokkos::parallel_reduce("count_live",range(0,cells),KOKKOS_LAMBDA(int k, int & sum) { sum += start(k / n,k % n); },initial_live);
  for (int s = 1; s <= steps; s++) {
    Kokkos::parallel_for("network_step",range(0,cells),network_step{model,net_cur,net_next,n});
    Kokkos::parallel_for("exact_step",range(0,cells),exact_step{exact_cur,exact_next,n});
    std::swap(net_cur,net_next); //two buffers, so no thread reads a neighbor that this step already changed
    std::swap(exact_cur,exact_next);
    int wrong = 0;
    Kokkos::parallel_reduce("count_differences",range(0,cells),KOKKOS_LAMBDA(int k, int & sum) {
      if (net_cur(k / n,k % n) != exact_cur(k / n,k % n)) sum++;
    },wrong);
    if (wrong > 0 && first_bad_step == 0) first_bad_step = s;
    worst = Kokkos::max(worst,wrong);
  }
  Kokkos::parallel_reduce("count_live",range(0,cells),KOKKOS_LAMBDA(int k, int & sum) { sum += net_cur(k / n,k % n); },final_live);
  std::printf("grid %d x %d = %d cells, %d steps, init %s\n", n, n, cells, steps, init.c_str());
  std::printf("live cells: %d at step 0, %d at step %d%s\n", initial_live, final_live, steps,
              final_live == 0 ? "  (state died out; the comparison below is weak)" : "");
  if (first_bad_step) {
    std::printf("verify:  network differs from exact first at step %d (worst step: %d cells)  FAIL\n", first_bad_step, worst);
  } else {
    std::printf("verify:  network matches exact at all %d steps  ok\n", steps);
  }
  if (!image.empty()) {
    auto const host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),net_cur);
    std::ofstream stream(image,std::ios::binary);
    stream << "P5\n" << n << " " << n << "\n255\n"; //binary pgm, live cells black
    for (int i = 0; i < n; i++) {
      for (int j = 0; j < n; j++) stream.put(host(i,j) ? 0 : static_cast<char>(255));
    }
    std::printf("image:   %s %s\n", image.c_str(), stream ? "written" : "could not be written");
  }

  double ms[2];
  for (int which = 0; which < 2; which++) { //0: network_step, 1: exact_step
    grid_t cur = net_cur, next = net_next;
    Kokkos::deep_copy(cur,start);
    Kokkos::Timer timer;
    for (int s = -1; s < steps; s++) { //step -1 is a warm-up launch
      if (s == 0) {
        Kokkos::fence();
        timer.reset();
      }
      if (which == 0) Kokkos::parallel_for("network_step",range(0,cells),network_step{model,cur,next,n});
      else Kokkos::parallel_for("exact_step",range(0,cells),exact_step{cur,next,n});
      std::swap(cur,next);
    }
    Kokkos::fence();
    ms[which] = 1e3 * timer.seconds() / steps;
  }
  std::printf("time:    network_step %8.3f ms/step, %7.3f Gcells/s (1 network call per cell)\n", ms[0], cells / ms[0] * 1e-6);
  std::printf("         exact_step   %8.3f ms/step, %7.3f Gcells/s (same stencil, no network)\n", ms[1], cells / ms[1] * 1e-6);
  std::printf("%s\n", first_bad_step ? "FAIL" : "PASS");
  return first_bad_step ? 1 : 0;
}
