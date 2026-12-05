# Figure captions

**inference_sweep.** Inference time per image of the 784-128-10 ReLU MNIST network (TensorFlow quickstart architecture) against batch size, on normalized test images already on the device; median of 5 trials. (a) CPU, (b) GPU. CPU: Intel Xeon Platinum 8358, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**inference_best.** Fastest time per image over all batch sizes for each implementation; open circles CPU, filled squares GPU.

**classify_sweep.** Time per image of full classification (raw pixels scaled by 1/255, network, argmax) against batch size. PONNI runs infer_one inside one kernel. (a) CPU, (b) GPU. CPU: Intel Xeon Platinum 8358, 20 threads; GPU: NVIDIA A100 80GB PCIe.

**classify_best.** Fastest time per image over all batch sizes for each implementation.
