import argparse
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from torch.profiler import ProfilerActivity, profile

here = Path(__file__).resolve().parent
dtypes = {"fp64": torch.float64, "fp32": torch.float32, "fp16": torch.float16}
parser = argparse.ArgumentParser()
parser.add_argument("--network", choices=("xor", "mnist"), required=True)
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--precision", choices=sorted(dtypes), default="fp32")
parser.add_argument("--threads", type=int, default=0, help="cpu threads (0 keeps the pytorch default)")
parser.add_argument("--output-dir", type=Path, default=Path("."))
parser.add_argument("--max-log2", type=int, default=None, help="largest batch is 2^k (default 24 for xor, 20 for mnist)")
parser.add_argument("--target-seconds", type=float, default=0.1)
parser.add_argument("--trials", type=int, default=5)
args = parser.parse_args()

if args.threads > 0:
    torch.set_num_threads(args.threads)
device, dtype = torch.device(args.device), dtypes[args.precision]
label = "gpu" if args.device == "cuda" else "cpu"
sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)
references = here / "generated" / "references"
generated = here.parent / args.network / "generated"
max_log2 = args.max_log2 if args.max_log2 is not None else (24 if args.network == "xor" else 20)


def seconds_per_call(fn):
    for _ in range(3):
        fn()
    sync()
    start = time.perf_counter()
    fn()
    sync()
    repeats = int(min(max(math.ceil(args.target_seconds / max(time.perf_counter() - start, 1e-9)), 1), 1_000_000))
    samples = []
    for _ in range(args.trials):
        start = time.perf_counter()
        for _ in range(repeats):
            fn()
        sync() #gpu launches are asynchronous, so only a synchronize marks the end of the work
        samples.append((time.perf_counter() - start) / repeats)
    return statistics.median(samples)


lines = (generated / "torch_mlp.txt").read_text().splitlines() #float32 weights as text, cast to the requested precision
activation = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}[lines[0].split()[1]]
layers = []
for i in range(1, len(lines), 3):
    _, out_features, in_features = lines[i].split()
    linear = torch.nn.Linear(int(in_features), int(out_features))
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([float(v) for v in lines[i + 1].split()]).reshape(linear.weight.shape))
        linear.bias.copy_(torch.tensor([float(v) for v in lines[i + 2].split()]))
    layers += [linear, activation()]
model = torch.nn.Sequential(*layers[:-1]).eval().to(dtype).to(device) #no activation after the output layer
generator = torch.Generator(device=device).manual_seed(0)
warm = torch.rand(4096, model[0].in_features, generator=generator, device=device).to(dtype)
with torch.inference_mode():
    start = time.perf_counter()
    while time.perf_counter() - start < 1.0: #about one second of work, so the clocks reach full speed before any timing
        model(warm)
        sync()

timing = []
with torch.inference_mode():
    if args.network == "xor":
        patterns = torch.from_numpy(np.fromfile(references / "xor_inputs.f64").reshape(16, 4))
        reference = torch.from_numpy(np.fromfile(references / "xor_logits.f64"))
        logits = model(patterns.to(device, dtype)).squeeze(1).double().cpu()
        parity = patterns.sum(dim=1).remainder(2) > 0.5
        correct, disagree = int(((logits > 0) == parity).sum()), int(((logits > 0) != (reference > 0)).sum())
        error = (logits - reference).abs()
        samples = 16
        probe = torch.randint(0, 2, (1 << 16, 4), generator=generator, device=device).to(dtype)
        for k in range(max_log2 + 1):
            x = torch.randint(0, 2, (1 << k, 4), generator=generator, device=device).to(dtype)
            seconds = seconds_per_call(lambda: model(x))
            timing.append(("inference", 1 << k, seconds, int(((model(x).squeeze(1) > 0) != (x.sum(dim=1).remainder(2) > 0.5)).sum())))
        step = lambda cur: (model(torch.stack((cur.roll(1, 0), cur.roll(-1, 0), cur.roll(-1, 1), cur.roll(1, 1)), dim=-1)
                                  .reshape(-1, 4).to(dtype)).reshape(cur.shape) > 0).to(torch.uint8) #neighbors in ponni order: n, s, e, w
        previous_n = 0
        for k in range(max_log2 + 1):
            n = int(math.floor(2 ** (k / 2) + 0.5)) #n*n steps through roughly 2^k cells, as in the ponni benchmark
            if n == previous_n:
                continue
            previous_n = n
            cur = torch.randint(0, 2, (n, n), generator=generator, device=device, dtype=torch.uint8)
            exact = cur.roll(1, 0) ^ cur.roll(-1, 0) ^ cur.roll(-1, 1) ^ cur.roll(1, 1)
            seconds = seconds_per_call(lambda: step(cur))
            timing.append(("automaton", n * n, seconds, int((step(cur) != exact).sum())))
    else:
        images = torch.from_numpy(np.fromfile(generated / "test_images.u8", dtype=np.uint8).reshape(10000, 784)).to(device)
        truth = torch.from_numpy(np.fromfile(generated / "test_labels.u8", dtype=np.uint8)).to(device)
        reference_predictions = torch.from_numpy(np.fromfile(references / "mnist_predictions.u8", dtype=np.uint8)).to(device)
        reference = torch.from_numpy(np.fromfile(references / "mnist_logits.f64").reshape(10000, 10))
        raw = model(images.to(dtype) / 255)
        predictions = raw.argmax(dim=1).to(torch.uint8)
        correct = int((predictions == truth).sum())
        disagree = int((predictions != reference_predictions).sum())
        error = (raw.double().cpu() - reference).abs()
        samples = 10000
        probe = (images[torch.arange(1 << 16, device=device) % 10000].to(dtype) / 255)
        classify = lambda batch_images: model(batch_images.to(dtype) / 255).argmax(dim=1).to(torch.uint8)
        for benchmark in ("inference", "classify"):
            for batch in sorted({1 << k for k in range(max_log2 + 1)} | {10000}):
                index = torch.arange(batch, device=device) % 10000 #image b is test image b % 10000
                batch_images = images[index]
                x = batch_images.to(dtype) / 255
                if benchmark == "inference":
                    seconds = seconds_per_call(lambda: model(x))
                    result = model(x).argmax(dim=1).to(torch.uint8)
                else:
                    seconds = seconds_per_call(lambda: classify(batch_images))
                    result = classify(batch_images)
                timing.append((benchmark, batch, seconds, int((result != reference_predictions[index]).sum())))

    tensor_cores = "no"
    if args.device == "cuda": #list the gpu kernels of one forward pass, and look for tensor-core kernel names
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            model(probe)
            torch.cuda.synchronize()
        names = sorted({e.key for e in prof.key_averages() if e.device_time_total > 0})
        markers = ("tensorop", "wmma", "16816", "1688", "884gemm", "s161616", "dmma", "hmma") #parts of cublas/cutlass tensor-core kernel names
        tensor_cores = "yes" if any(marker in name for name in names for marker in markers) else "no"
        print(f"gpu kernels for one {args.precision} forward pass (batch 65536), tensor cores: {tensor_cores}")
        for name in names:
            print("   ", name[:140])
print(f"accuracy: {correct}/{samples} correct, {disagree} differ from fp64, max |logit error| {float(error.max()):.3e}")

stem = f"pytorch_{args.network}_{label}_{args.precision}"
with (args.output_dir / f"precision_{stem}.csv").open("w") as stream:
    stream.write("network,benchmark,implementation,precision,device,batch,seconds_per_call,ns_per_sample,wrong\n")
    for benchmark, batch, seconds, wrong in timing:
        stream.write(f"{args.network},{benchmark},pytorch eager,{args.precision},{label},{batch},{seconds:.6e},{seconds / batch * 1e9:.6e},{wrong}\n")
        print(f"{benchmark:<9}  pytorch eager  {args.precision}  {label}  batch {batch:9d}  {seconds / batch * 1e9:12.3f} ns/sample  wrong {wrong}")
with (args.output_dir / f"accuracy_{stem}.csv").open("w") as stream:
    stream.write("network,implementation,precision,device,samples,accuracy,disagree_vs_fp64,max_abs_error,mean_abs_error,tensor_cores\n")
    stream.write(f"{args.network},pytorch eager,{args.precision},{label},{samples},{correct / samples:.6f},{disagree},"
                 f"{float(error.max()):.6e},{float(error.mean()):.6e},{tensor_cores}\n")
