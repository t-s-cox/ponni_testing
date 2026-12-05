# Figure captions

**inference_sweep.** Inference time per sample of the 4-8-1 tanh XOR network against batch size, on random 4-bit inputs already on the device; median of 5 trials. (a) CPU, (b) GPU. CPU: Intel Xeon Platinum 8358, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**inference_best.** Fastest time per sample over all batch sizes for each implementation; open circles CPU, filled squares GPU.

**automaton_sweep.** Time per cell of one 2D automaton step (gather four neighbors, network, threshold) against grid size. PONNI runs infer_one inside the stencil kernel. (a) CPU, (b) GPU. CPU: Intel Xeon Platinum 8358, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**automaton_best.** Fastest time per cell over all grid sizes for each implementation.
