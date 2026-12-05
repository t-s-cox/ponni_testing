#!/bin/bash
#SBATCH --job-name=mnist-bench
#SBATCH --partition=work1
#SBATCH --gpus=a100:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=results/slurm-%j.out
set -eo pipefail

dir=${SLURM_SUBMIT_DIR:-$PWD} #slurm runs a copy of this file, so find the project from the submit folder
if [[ ! -f "$dir/train.py" ]]; then
  echo "submit from the mnist folder: cd mnist && sbatch run.sh"
  exit 1
fi
root=$(cd "$dir/.." && pwd)
kokkos=$root/external/ponni/unit/externals/kokkos
py=$root/.venv/bin/python
hidden=${hidden:-128}
max_log2=${max_log2:-20}
target_seconds=${target_seconds:-0.1}
sweep=(--max-log2 "$max_log2" --target-seconds "$target_seconds")
threads=${SLURM_CPUS_PER_TASK:-20}
results=$dir/results/${SLURM_JOB_ID:-local}
failed=()
run() { #run one step; record a failure but continue with the other steps
  echo "=== $*"
  "$@" || failed+=("$(basename "$1") ${*:2}")
}

if [[ ! -x "$py" ]]; then
  echo "missing $py; make it on a login node: python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt"
  exit 1
fi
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
  echo "hidden $hidden, batches 1 to 2^$max_log2 plus 10000, about $target_seconds s per trial"
  "$py" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
} | tee "$results/run_info.txt"

echo "=== download (if necessary) and check mnist, train, export to onnx, and compile with the ponni generator"
"$dir/download.sh" "$dir/data"
"$py" -I "$dir/train.py" --hidden "$hidden" 2>&1 | grep -v "pthread_setaffinity_np" #onnxruntime cannot pin threads inside a slurm cpuset
cp "$dir/generated/mnist.onnx" "$results/"

export OMP_NUM_THREADS=$threads OMP_PROC_BIND=spread OMP_PLACES=threads
run cmake -S "$dir" -B "$dir/build/gpu" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER="$kokkos/bin/nvcc_wrapper" \
    -Dkokkos_source_dir="$kokkos" -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_AMPERE80=ON
run cmake --build "$dir/build/gpu" -j "$threads"
run cmake -S "$dir" -B "$dir/build/cpu" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ \
    -Dkokkos_source_dir="$kokkos" -DKokkos_ENABLE_OPENMP=ON -DKokkos_ARCH_NATIVE=ON #built and run on the same node
run cmake --build "$dir/build/cpu" -j "$threads"
run "$dir/build/gpu/bench_ponni" "${sweep[@]}" --output "$results/ponni_gpu.csv"
run "$dir/build/cpu/bench_ponni" "${sweep[@]}" --output "$results/ponni_cpu.csv"

module unload cuda/12.3.0 #torch has its own cuda 12.6 runtime; the system 12.3 runtime would shadow it
torch_dir=$("$py" -c "import torch, os; print(os.path.dirname(torch.__file__))")
run cmake -S "$dir/libtorch" -B "$dir/build/libtorch" -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ -Dtorch_dir="$torch_dir"
run cmake --build "$dir/build/libtorch" -j "$threads"
run "$dir/build/libtorch/bench_libtorch" --device cuda "${sweep[@]}" --output "$results/libtorch_gpu.csv"
run "$dir/build/libtorch/bench_libtorch" --device cpu --threads "$threads" "${sweep[@]}" --output "$results/libtorch_cpu.csv"
for mode in eager compile; do
  run "$py" -I "$dir/bench_pytorch.py" --device cuda --mode $mode "${sweep[@]}" --output "$results/pytorch_${mode}_gpu.csv"
  run "$py" -I "$dir/bench_pytorch.py" --device cpu --mode $mode --threads "$threads" "${sweep[@]}" --output "$results/pytorch_${mode}_cpu.csv"
done

echo "=== plot"
run "$py" "$dir/plot.py" "$results" --cpu "$cpu_name, $threads threads" --gpu "$gpu_name" --network "784→${hidden}→10 ReLU MLP (MNIST)"
if (( ${#failed[@]} )); then
  printf 'FAILED: %s\n' "${failed[@]}"
  exit 1
fi
echo "PASS: results in $results"
