# Roofline points (A100 80GB PCIe, FP32)

Arithmetic intensity uses only the necessary bytes (FP32 inputs read and outputs written once per sample); FLOP = 2 per multiply-add, activations and biases not counted. Peak 19.5 TFLOP/s and 1,935 GB/s from the NVIDIA A100 datasheet.

| network | implementation | FLOP/byte | fastest ns/sample | TFLOP/s | roof TFLOP/s | of roof |
|---|---|---|---|---|---|---|
| XOR 4-8-1 | PONNI | 4.0 | 0.0188 | 4.25 | 7.74 | 55.0% |
| XOR 4-8-1 | PyTorch | 4.0 | 0.2598 | 0.308 | 7.74 | 4.0% |
| WorkspaceLevels | PONNI | 65.3 | 0.7424 | 5.63 | 19.5 | 28.9% |
| MNIST 784-128-10 | PONNI | 64.0 | 269.3 | 0.755 | 19.5 | 3.9% |
| MNIST 784-128-10 | PyTorch | 64.0 | 12.45 | 16.3 | 19.5 | 83.7% |
