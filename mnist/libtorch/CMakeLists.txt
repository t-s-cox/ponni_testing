cmake_minimum_required(VERSION 3.22)
project(mnist_libtorch LANGUAGES CXX)

set(torch_dir "" CACHE PATH "torch package folder: python -c 'import torch, os; print(os.path.dirname(torch.__file__))'")
if(NOT EXISTS "${torch_dir}/lib/libtorch.so")
  message(FATAL_ERROR "set -Dtorch_dir to the installed torch package (no lib/libtorch.so under '${torch_dir}')")
endif()

#the torch cmake config wants a system cuda as new as its own; the pip package has its own cuda, so link its libraries directly
add_executable(bench_libtorch ${CMAKE_CURRENT_SOURCE_DIR}/../bench_libtorch.cpp)
target_compile_features(bench_libtorch PRIVATE cxx_std_20)
target_include_directories(bench_libtorch SYSTEM PRIVATE ${torch_dir}/include ${torch_dir}/include/torch/csrc/api/include)
target_compile_definitions(bench_libtorch PRIVATE default_generated_dir="${CMAKE_CURRENT_SOURCE_DIR}/../generated")
target_link_libraries(bench_libtorch PRIVATE ${torch_dir}/lib/libtorch.so ${torch_dir}/lib/libtorch_cpu.so ${torch_dir}/lib/libc10.so)
if(EXISTS "${torch_dir}/lib/libtorch_cuda.so")
  target_link_libraries(bench_libtorch PRIVATE
    -Wl,--no-as-needed ${torch_dir}/lib/libtorch_cuda.so -Wl,--as-needed #no direct calls, but loading it registers the cuda backend
    ${torch_dir}/lib/libc10_cuda.so)
endif()
set_target_properties(bench_libtorch PROPERTIES BUILD_RPATH ${torch_dir}/lib)
