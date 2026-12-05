# Figure captions

**Fig. levels_sweep.** Inference time per sample of PONNI's WorkspaceLevels test network (12 inputs, 4 outputs, eleven tanh dense layers with two shared branches) compiled at workspace-reduction levels 1-5, against batch size. (a) CPU, (b) GPU. FP32 infer_batch; median of 5 trials. CPU: Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**Fig. levels_best.** Fastest time per sample (over batch sizes) at each level, relative to level 1. Levels 1-5 store 66, 66, 63, 61 and 36 floats per sample and add 0, 0, 0, 360 and 960 multiply-adds per sample.

**Fig. precision_inference.** Inference time per sample against batch size for PONNI at FP64, FP32 and FP16 (infer_batch_half2, GPU only) and PyTorch eager at FP64 (CPU) and FP32. No run in this figure uses tensor cores. (a) XOR, CPU; (b) XOR, GPU; (c) MNIST, CPU; (d) MNIST, GPU. CPU: Intel(R) Xeon(R) Platinum 8358 CPU @ 2.60GHz, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**Fig. precision_application.** Time per sample of the full application step: the XOR cellular-automaton step (gather four neighbors, network, threshold) and MNIST classification (scale raw pixels, network, argmax). PONNI runs infer_one inside one kernel; PyTorch runs eager tensor operations. FP16 is absent because PONNI's infer_one has no FP16 form.

**Fig. precision_accuracy.** Largest absolute logit error against a float64 NumPy reference that uses the same float32 weights, over all 16 XOR inputs (a) and the 10,000 MNIST test images (b). The columns give the XOR inputs classified correctly, and MNIST test accuracy with, in parentheses, the number of predictions that differ from the float64 reference. Runs on tensor cores are listed in summary.md only.

**Fig. supplementary_tensor_cores.** GPU results including PyTorch FP64 and FP16, whose matrix multiplies run on the A100's tensor cores (cuBLAS/CUTLASS tensorop kernels; PyTorch has no switch to avoid them). PONNI never uses tensor cores.

**Fig. precision_gpu.** GPU panels of precision_inference, for slides: (a) XOR, (b) MNIST.
