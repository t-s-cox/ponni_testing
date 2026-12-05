# Benchmark summary

- network: 4→8→1 tanh MLP (4-input parity)
- cpu: Intel Xeon Platinum 8358, 20 threads
- gpu: NVIDIA A100 80GB PCIe
- wrong answers across all runs: 0

## inference

| implementation | device | fastest ns/sample | at batch | batch-1 time per call |
|---|---|---|---|---|
| PONNI infer_batch | CPU | 7.821 | 8,388,608 | 3.4 µs |
| PONNI infer_batch | GPU | 0.0188 | 16,777,216 | 3.1 µs |
| PONNI infer_one | CPU | 7.597 | 16,777,216 | 3.5 µs |
| PONNI infer_one | GPU | 0.019 | 16,777,216 | 3.1 µs |
| PyTorch eager | CPU | 2.728 | 16,777,216 | 18.3 µs |
| PyTorch eager | GPU | 0.2598 | 16,777,216 | 43.8 µs |
| PyTorch torch.compile | CPU | 15.84 | 524,288 | 41.0 µs |
| PyTorch torch.compile | GPU | 0.5461 | 4,194,304 | 105.7 µs |
| LibTorch | CPU | 1.256 | 131,072 | 8.7 µs |
| LibTorch | GPU | 0.2597 | 16,777,216 | 31.1 µs |

## automaton

| implementation | device | fastest ns/sample | at batch | batch-1 time per call |
|---|---|---|---|---|
| PONNI infer_one | CPU | 8.214 | 8,386,816 | 3.3 µs |
| PONNI infer_one | GPU | 0.01951 | 16,777,216 | 3.5 µs |
| PyTorch eager | CPU | 2.033 | 262,144 | 53.4 µs |
| PyTorch eager | GPU | 0.3322 | 16,777,216 | 121.2 µs |
| PyTorch torch.compile | CPU | 27.1 | 524,176 | 57.0 µs |
| PyTorch torch.compile | GPU | 0.7225 | 16,777,216 | 89.9 µs |
| LibTorch | CPU | 1.518 | 524,176 | 29.7 µs |
| LibTorch | GPU | 0.3322 | 16,777,216 | 81.6 µs |
