cmake_minimum_required(VERSION 3.22)
project(xor LANGUAGES CXX)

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

foreach(program automaton bench_ponni)
  add_executable(${program} ${program}.cpp)
  target_link_libraries(${program} PRIVATE ponni)
  target_include_directories(${program} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/generated)
  target_compile_definitions(${program} PRIVATE default_generated_dir="${CMAKE_CURRENT_SOURCE_DIR}/generated")
  if(add_relaxed_constexpr)
    target_compile_options(${program} PRIVATE --expt-relaxed-constexpr)
  endif()
endforeach()
