# Study summary

CPU: Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz, 20 threads; GPU: NVIDIA A100 80GB PCIe

## Workspace-reduction levels (WorkspaceLevels network, FP32)

| level | floats per sample | extra multiply-adds | GPU registers | GPU stack bytes | best CPU ns | best GPU ns |
|---|---|---|---|---|---|---|
| 1 | 66 | 0 | 80 | 0 | 158.6 | 0.7758 |
| 2 | 66 | 0 | 80 | 0 | 154.4 | 0.7564 |
| 3 | 63 | 0 | 96 | 0 | 154.6 | 0.7424 |
| 4 | 61 | 360 | 56 | 248 | 184.6 | 0.739 |
| 5 | 36 | 960 | 71 | 0 | 241.4 | 0.8648 |

Largest output difference from level 1 at any level, batch or device: 2.38e-07

## Precision: fastest time per sample (ns)

| network | benchmark | implementation | precision | CPU | GPU |
|---|---|---|---|---|---|
| xor | inference | PONNI | FP64 | 8.082 | 0.06348 |
| xor | inference | PONNI | FP32 | 7.837 | 0.01926 |
| xor | inference | PONNI | FP16 | - | 0.01631 |
| xor | inference | PyTorch eager | FP64 | 1.511 | 0.5269 (TC) |
| xor | inference | PyTorch eager | FP32 | 1.676 | 0.2609 |
| xor | inference | PyTorch eager | FP16 | - | 0.1279 (TC) |
| xor | automaton | PONNI | FP64 | 8.512 | 0.06232 |
| xor | automaton | PONNI | FP32 | 8.23 | 0.01995 |
| xor | automaton | PyTorch eager | FP64 | 3.193 | 0.5146 (TC) |
| xor | automaton | PyTorch eager | FP32 | 2.155 | 0.334 |
| xor | automaton | PyTorch eager | FP16 | - | 0.1958 (TC) |
| mnist | inference | PONNI | FP64 | 5779 | 482.1 |
| mnist | inference | PONNI | FP32 | 5759 | 270.1 |
| mnist | inference | PONNI | FP16 | - | 129.2 |
| mnist | inference | PyTorch eager | FP64 | 194.6 | 14.46 (TC) |
| mnist | inference | PyTorch eager | FP32 | 86.08 | 12.64 |
| mnist | inference | PyTorch eager | FP16 | - | 1.854 (TC) |
| mnist | classify | PONNI | FP64 | 5765 | 492 |
| mnist | classify | PONNI | FP32 | 5786 | 248.3 |
| mnist | classify | PyTorch eager | FP64 | 387.5 | 26.77 (TC) |
| mnist | classify | PyTorch eager | FP32 | 179 | 19.95 |
| mnist | classify | PyTorch eager | FP16 | - | 7.24 (TC) |

TC: this GPU run's matrix multiplies used tensor cores (CPU runs never do).

## Accuracy against the float64 reference

| network | implementation | precision | device | samples | accuracy | differ from FP64 | max abs error | mean abs error | tensor cores |
|---|---|---|---|---|---|---|---|---|---|
| mnist | ponni infer_batch | FP64 | cpu | 10000 | 0.9773 | 0 | 2.13e-14 | 1.72e-15 | no |
| mnist | ponni infer_batch | FP64 | gpu | 10000 | 0.9773 | 0 | 1.78e-14 | 1.69e-15 | no |
| mnist | ponni infer_batch | FP32 | cpu | 10000 | 0.9773 | 0 | 1.36e-05 | 9.7e-07 | no |
| mnist | ponni infer_batch | FP32 | gpu | 10000 | 0.9773 | 0 | 1.36e-05 | 9.64e-07 | no |
| mnist | ponni infer_batch_half2 | FP16 | gpu | 10000 | 0.9773 | 0 | 0.116 | 0.0079 | no |
| mnist | pytorch eager | FP64 | cpu | 10000 | 0.9773 | 0 | 1.78e-14 | 1.09e-15 | no |
| mnist | pytorch eager | FP64 | gpu | 10000 | 0.9773 | 0 | 1.42e-14 | 1.02e-15 | yes |
| mnist | pytorch eager | FP32 | cpu | 10000 | 0.9773 | 0 | 1.05e-05 | 8.47e-07 | no |
| mnist | pytorch eager | FP32 | gpu | 10000 | 0.9773 | 0 | 9.88e-06 | 8.79e-07 | no |
| mnist | pytorch eager | FP16 | gpu | 10000 | 0.9773 | 0 | 0.0168 | 0.00154 | yes |
| xor | ponni infer_batch | FP64 | cpu | 16 | 1.0000 | 0 | 3.55e-15 | 6.66e-16 | no |
| xor | ponni infer_batch | FP64 | gpu | 16 | 1.0000 | 0 | 3.55e-15 | 6.66e-16 | no |
| xor | ponni infer_batch | FP32 | cpu | 16 | 1.0000 | 0 | 1.9e-06 | 7.61e-07 | no |
| xor | ponni infer_batch | FP32 | gpu | 16 | 1.0000 | 0 | 1.9e-06 | 7.61e-07 | no |
| xor | ponni infer_batch_half2 | FP16 | gpu | 16 | 1.0000 | 0 | 0.0138 | 0.00558 | no |
| xor | pytorch eager | FP64 | cpu | 16 | 1.0000 | 0 | 3.55e-15 | 1.67e-15 | no |
| xor | pytorch eager | FP64 | gpu | 16 | 1.0000 | 0 | 3.55e-15 | 1.33e-15 | yes |
| xor | pytorch eager | FP32 | cpu | 16 | 1.0000 | 0 | 1.16e-06 | 3.89e-07 | no |
| xor | pytorch eager | FP32 | gpu | 16 | 1.0000 | 0 | 1.86e-06 | 5.73e-07 | no |
| xor | pytorch eager | FP16 | gpu | 16 | 1.0000 | 0 | 0.00972 | 0.00332 | yes |
