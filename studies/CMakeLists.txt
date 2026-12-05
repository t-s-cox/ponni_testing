cmake_minimum_required(VERSION 3.22)
project(studies LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20) #ponni uses c++20 requires-clauses
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(ponni_dir "${CMAKE_CURRENT_SOURCE_DIR}/../external/ponni" CACHE PATH "ponni source tree")
set(kokkos_source_dir "" CACHE PATH "build kokkos from this source tree; empty uses an installed kokkos (set Kokkos_ROOT)")

#ponni small arrays call std::array members from device code, which nvcc allows only with relaxed constexpr
if(kokkos_source_dir)
  if(Kokkos_ENABLE_CUDA)
    set(Kokkos_ENABLE_CUDA_CONSTEXPR ON CACHE BOOL "required by ponni device code")
  endif()
  add_subdirectory(${kokkos_source_dir} kokkos)
else()
  find_package(Kokkos REQUIRED)
  if(Kokkos_ENABLE_CUDA AND NOT "CUDA_CONSTEXPR" IN_LIST Kokkos_OPTIONS)
    set(add_relaxed_constexpr ON)
  endif()
endif()

set(CMAKE_POLICY_VERSION_MINIMUM 3.5) #ponni asks for cmake 3.0, which cmake 4 refuses
add_subdirectory(${ponni_dir} ponni)

set(levels ${CMAKE_CURRENT_SOURCE_DIR}/generated/levels)
set(references ${CMAKE_CURRENT_SOURCE_DIR}/generated/references)
set(xor_generated ${CMAKE_CURRENT_SOURCE_DIR}/../xor/generated)
set(mnist_generated ${CMAKE_CURRENT_SOURCE_DIR}/../mnist/generated)

add_executable(bench_levels bench_levels.cpp)
target_include_directories(bench_levels PRIVATE ${levels}/L1 ${levels}/L2 ${levels}/L3 ${levels}/L4 ${levels}/L5)
target_compile_definitions(bench_levels PRIVATE levels_dir="${levels}")
add_executable(bench_precision_xor bench_precision_xor.cpp)
target_include_directories(bench_precision_xor PRIVATE ${xor_generated})
target_compile_definitions(bench_precision_xor PRIVATE xor_generated_dir="${xor_generated}" references_dir="${references}")
add_executable(bench_precision_mnist bench_precision_mnist.cpp)
target_include_directories(bench_precision_mnist PRIVATE ${mnist_generated})
target_compile_definitions(bench_precision_mnist PRIVATE mnist_generated_dir="${mnist_generated}" references_dir="${references}")
foreach(program bench_levels bench_precision_xor bench_precision_mnist)
  target_link_libraries(${program} PRIVATE ponni)
  if(add_relaxed_constexpr)
    target_compile_options(${program} PRIVATE --expt-relaxed-constexpr)
  endif()
endforeach()
