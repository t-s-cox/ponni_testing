# Benchmark summary

- network: 784→128→10 ReLU MLP (MNIST)
- cpu: Intel Xeon Platinum 8358, 20 threads
- gpu: NVIDIA A100 80GB PCIe
- test-set predictions that differ from the PyTorch reference, summed over all runs: 0

## inference

| implementation | device | fastest ns/image | at batch | batch-1 time per call | test accuracy |
|---|---|---|---|---|---|
| PONNI infer_batch | CPU | 5726 | 10,000 | 116.3 µs | 0.9773 |
| PONNI infer_batch | GPU | 269.3 | 1,048,576 | 3071.9 µs | 0.9773 |
| PONNI infer_one | CPU | 5725 | 10,000 | 116.2 µs | 0.9773 |
| PONNI infer_one | GPU | 269.4 | 1,048,576 | 3072.4 µs | 0.9773 |
| PyTorch eager | CPU | 77.49 | 10,000 | 23.1 µs | 0.9773 |
| PyTorch eager | GPU | 12.45 | 1,048,576 | 37.9 µs | 0.9773 |
| PyTorch torch.compile | CPU | 108.5 | 10,000 | 61.1 µs | 0.9773 |
| PyTorch torch.compile | GPU | 12.29 | 1,048,576 | 91.9 µs | 0.9773 |
| LibTorch | CPU | 76.67 | 10,000 | 13.3 µs | 0.9773 |
| LibTorch | GPU | 12.45 | 1,048,576 | 25.2 µs | 0.9773 |

## classify

| implementation | device | fastest ns/image | at batch | batch-1 time per call | test accuracy |
|---|---|---|---|---|---|
| PONNI infer_one | CPU | 5761 | 10,000 | 117.0 µs | 0.9773 |
| PONNI infer_one | GPU | 248 | 262,144 | 1826.0 µs | 0.9773 |
| PyTorch eager | CPU | 145.3 | 8,192 | 38.5 µs | 0.9773 |
| PyTorch eager | GPU | 19.9 | 1,048,576 | 75.2 µs | 0.9773 |
| PyTorch torch.compile | CPU | 355.1 | 8,192 | 59.8 µs | 0.9773 |
| PyTorch torch.compile | GPU | 15.62 | 262,144 | 95.4 µs | 0.9773 |
| LibTorch | CPU | 175.3 | 4,096 | 21.6 µs | 0.9773 |
| LibTorch | GPU | 19.89 | 1,048,576 | 52.9 µs | 0.9773 |
