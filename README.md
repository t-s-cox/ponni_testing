# PONNI on Palmetto

Fall 2026 work with [PONNI](https://github.com/mrnorman/ponni) (POrtable Neural Network Inferencing, Matt Norman, ORNL):
small neural networks trained in PyTorch, exported to ONNX, compiled by the PONNI generator into
[Kokkos](https://github.com/kokkos/kokkos) C++ headers, and compared with PyTorch and LibTorch
on an NVIDIA A100 and an Intel Xeon. The final report is in `report/PONNI_final_report.docx` and corresponding slides in
`presentation/PONNI_semester_update.pptx`.

## Layout

| Folder | Contents |
|---|---|
| `external/ponni` | PONNI, not in this repository (step 1 gets it): commit `0d6c259` of [mrnorman/ponni](https://github.com/mrnorman/ponni), with Kokkos 5.2.0 in `unit/externals/kokkos` |
| `xor` | 4-8-1 tanh network for 4-input parity; the 2D XOR automaton (`automaton.cpp`); PONNI, PyTorch and LibTorch benchmarks |
| `mnist` | 784-128-10 ReLU MNIST classifier; inference and classification benchmarks |
| `studies` | workspace-reduction levels 1-5 on the PONNI test network; FP64/FP32/FP16 speed and accuracy |
| `figures` | workspace diagrams, roofline, automaton images (`output/`); `data/` holds the automaton states they use |
| `presentation` | slide deck and the script that builds it |
| `report` | final report |
| `requirements.txt`, `.venv` | the Python environment for all folders |

Each of `xor`, `mnist` and `studies` has `train.py` or the study scripts, the benchmark sources, `CMakeLists.txt`,
`run.sh` (one Slurm job that does everything), `plot.py`, `generated/` (the trained model and the PONNI header) and
`results/<job id>/` (the CSV files, figures, `summary.md`, `captions.md` and `run_info.txt` of the run in the report,
with its Slurm log beside it).

## Reproduce

1. Get this repository, PONNI (commit `0d6c259`, the version in the report) and Kokkos 5.2.0, and make the Python
   environment. Do this once, on a login node:

   ```bash
   git clone https://github.com/t-s-cox/ponni_testing.git ~/ponni_testing
   cd ~/ponni_testing
   git clone https://github.com/mrnorman/ponni.git external/ponni
   git -C external/ponni checkout 0d6c259
   git -C external/ponni -c url.https://github.com/.insteadOf=git@github.com: \
       submodule update --init --checkout unit/externals/kokkos      #https, so no github ssh key is necessary
   module load anaconda3/2023.09-0                  #python 3.11.5
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt
   ```

2. Run the three jobs (A100, 20 cores). Each job trains, compiles with PONNI, builds Kokkos and the benchmarks from
   source, runs every benchmark, and plots. Run `studies` after the other two, because it uses their trained models.
   The `mnist` job downloads the MNIST files into `mnist/data` if they are not there.

   ```bash
   cd xor && sbatch run.sh            #6 min in the report run
   cd ../mnist && sbatch run.sh       #12 min
   cd ../studies && sbatch run.sh     #21 min
   ```

   The first run of each job takes up to about 15 minutes more, because it compiles Kokkos into `build/`.

   A short test of the whole chain: `sbatch --export=ALL,max_log2=8,target_seconds=0.02 run.sh` (mnist), and
   `sbatch --export=ALL,levels_max_log2=8,xor_max_log2=10,mnist_max_log2=8,target_seconds=0.02 run.sh` (studies).

3. Make the remaining figures. `make_figures.py` reads the job ids of the runs in the report; change them for new runs.

   ```bash
   xor/build/cpu/automaton --n 255 --init pattern --steps 63 --image figures/data/pattern_63.pgm
   xor/build/cpu/automaton --n 255 --init pattern --steps 64 --image figures/data/pattern_64.pgm
   cd figures && for s in workspace_xor workspace_levels make_figures; do ../.venv/bin/python $s.py; done
   ```

4. Build the slides (needs Node.js, for example from `conda create -p ~/node -c conda-forge nodejs`):

   ```bash
   cd presentation && npm install && node build_deck.js
   ```

Expect the same correctness results (0 wrong answers, 97.73% MNIST accuracy, 0 changed predictions) and timings
within a few percent. Training runs on the CPU, so the weights repeat bit for bit only on the same CPU model and thread
count (the A100 nodes have an Intel Xeon Platinum 8358). On another CPU they differ in about the fifth digit: the XOR
network still gets all 16 cases right, and the MNIST accuracy can change slightly.

## Profiling (Nsight Compute)

Palmetto does not let users read GPU counters (`RmProfilingAdminOnly=1`), so profile on another machine. The automaton
kernels are named functors; skipping 105 launches selects a launch in the timing phase:

```bash
ncu --kernel-name-base demangled -k regex:network_step --launch-skip 105 --launch-count 1 --set full -o automaton_network xor/build/gpu/automaton
ncu --kernel-name-base demangled -k regex:exact_step   --launch-skip 105 --launch-count 1 --set full -o automaton_exact   xor/build/gpu/automaton
```

The MNIST classification kernel is `classify_step` in `mnist/build/gpu/bench_ponni`.
