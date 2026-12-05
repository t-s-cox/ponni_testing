#!/bin/bash
#SBATCH --job-name=ponni-studies
#SBATCH --partition=work1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=results/slurm-%j.out
set -eo pipefail

dir=${SLURM_SUBMIT_DIR:-$PWD} #slurm runs a copy of this file, so find the project from the submit folder
if [[ ! -f "$dir/plot.py" || ! -f "$dir/bench_levels.cpp" ]]; then
  echo "submit from the studies folder: cd studies && sbatch run.sh"
  exit 1
fi
root=$(cd "$dir/.." && pwd)
kokkos=$root/external/ponni/unit/externals/kokkos
py=$root/.venv/bin/python
levels_max_log2=${levels_max_log2:-22}
xor_max_log2=${xor_max_log2:-24}
mnist_max_log2=${mnist_max_log2:-20}
target_seconds=${target_seconds:-0.1}
threads=${SLURM_CPUS_PER_TASK:-20}
results=$dir/results/${SLURM_JOB_ID:-local}
failed=()
run() { #run one step; record a failure but continue with the other steps
  echo "=== $*"
  "$@" || failed+=("$(basename "$1") ${*:2}")
}

for needed in "$py" "$root/xor/generated/weights.ponni" "$root/mnist/generated/test_images.u8"; do
  if [[ ! -e "$needed" ]]; then
    echo "missing $needed: make the python environment and run xor/train.py and mnist/train.py first"
    exit 1
  fi
done
[[ -z "$(command -v module)" && -n "$MODULESHOME" ]] && source "$MODULESHOME/init/bash"
module purge
module load gcc/12.3.0 cuda/12.3.0 cmake/3.30.5
mkdir -p "$results"
gpu_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
cpu_name=$(lscpu | sed -n 's/^Model name: *//p' | head -1)
{
  echo "job ${SLURM_JOB_ID:-local} on $(hostname), $(date)"
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  echo "$cpu_name, $threads threads"
  echo "levels batches to 2^$levels_max_log2, xor to 2^$xor_max_log2, mnist to 2^$mnist_max_log2, about $target_seconds s per trial"
  "$py" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
} | tee "$results/run_info.txt"

echo "=== compile the workspace-levels test network at levels 1-5, and write the float64 references"
"$py" -I "$dir/compile_levels.py" 2>&1 | grep -v "pthread_setaffinity_np" #onnxruntime cannot pin threads inside a slurm cpuset
"$py" -I "$dir/make_references.py"
cp "$dir/generated/levels/levels_info.csv" "$results/"

export OMP_NUM_THREADS=$threads OMP_PROC_BIND=spread OMP_PLACES=threads
run cmake -S "$dir" -B "$dir/build/gpu" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$kokkos/bin/nvcc_wrapper" \
    -Dkokkos_source_dir="$kokkos" -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON
run cmake --build "$dir/build/gpu" -j "$threads"
run cmake -S "$dir" -B "$dir/build/cpu" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
    -Dkokkos_source_dir="$kokkos" -DKokkos_ENABLE_OPENMP=ON -DKokkos_ARCH_NATIVE=ON #built and run on the same node
run cmake --build "$dir/build/cpu" -j "$threads"
run "$py" "$dir/kernel_resources.py" "$dir/build/gpu/bench_levels" levels --output "$results/resources_levels.csv"
run "$py" "$dir/kernel_resources.py" "$dir/build/gpu/bench_precision_xor" xor --output "$results/resources_xor.csv"
run "$py" "$dir/kernel_resources.py" "$dir/build/gpu/bench_precision_mnist" mnist --output "$results/resources_mnist.csv"
for device in gpu cpu; do
  run "$dir/build/$device/bench_levels" --max-log2 "$levels_max_log2" --target-seconds "$target_seconds" --output "$results/levels_$device.csv"
  run "$dir/build/$device/bench_precision_xor" --max-log2 "$xor_max_log2" --target-seconds "$target_seconds" --output-dir "$results"
  run "$dir/build/$device/bench_precision_mnist" --max-log2 "$mnist_max_log2" --target-seconds "$target_seconds" --output-dir "$results"
done

module unload cuda/12.3.0 #torch has its own cuda 12.6 runtime; the system 12.3 runtime would shadow it
for network in xor mnist; do
  limit=$xor_max_log2
  [[ $network == mnist ]] && limit=$mnist_max_log2
  for precision in fp64 fp32; do
    run "$py" -I "$dir/bench_precision_pytorch.py" --network $network --device cpu --precision $precision --threads "$threads" \
        --max-log2 "$limit" --target-seconds "$target_seconds" --output-dir "$results"
  done
  for precision in fp64 fp32 fp16; do #fp64 and fp16 matrix multiplies use tensor cores; only the supplementary figure shows them
    run "$py" -I "$dir/bench_precision_pytorch.py" --network $network --device cuda --precision $precision \
        --max-log2 "$limit" --target-seconds "$target_seconds" --output-dir "$results"
  done
done

echo "=== plot"
run "$py" "$dir/plot.py" "$results" --cpu "$cpu_name, $threads threads" --gpu "$gpu_name"
if (( ${#failed[@]} )); then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "PASS: results in $results"
