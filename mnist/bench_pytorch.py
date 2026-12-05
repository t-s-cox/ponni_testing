import argparse
import math
from pathlib import Path
import statistics
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--mode", choices=("eager", "compile"), default="eager")
parser.add_argument("--threads", type=int, default=0, help="cpu threads (0 keeps the pytorch default)")
parser.add_argument("--generated-dir", type=Path, default=here / "generated")
parser.add_argument("--output", type=Path, default=Path("pytorch.csv"))
parser.add_argument("--max-log2", type=int, default=20)
parser.add_argument("--target-seconds", type=float, default=0.1)
parser.add_argument("--trials", type=int, default=5)
args = parser.parse_args()

if args.threads > 0:
    torch.set_num_threads(args.threads)
device = torch.device(args.device)
label = "gpu" if args.device == "cuda" else "cpu"
implementation = f"pytorch {args.mode}"
sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)

lines = (args.generated_dir / "torch_mlp.txt").read_text().splitlines() #"activation relu", then for each layer: "linear out in", weights, biases
activation = {"relu": torch.nn.ReLU, "tanh": torch.nn.Tanh}[lines[0].split()[1]]
layers = []
for i in range(1, len(lines), 3):
    _, out_features, in_features = lines[i].split()
    linear = torch.nn.Linear(int(in_features), int(out_features))
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([float(v) for v in lines[i + 1].split()]).reshape(linear.weight.shape))
        linear.bias.copy_(torch.tensor([float(v) for v in lines[i + 2].split()]))
    layers += [linear, activation()]
model = torch.nn.Sequential(*layers[:-1]).eval().to(device) #no activation after the output layer
classify = lambda images: model(images.float() / 255).argmax(dim=1).to(torch.uint8) #raw pixels to the predicted digit
model_call = model
if args.mode == "compile":
    model_call = torch.compile(model, dynamic=True) #one compiled graph for all batch sizes
    classify = torch.compile(classify, dynamic=True)
print(f"{implementation} on {label}: torch {torch.__version__}, {torch.get_num_threads()} cpu threads")

read = lambda name: torch.from_numpy(np.fromfile(args.generated_dir / name, dtype=np.uint8)).to(device)
test_images = read("test_images.u8").reshape(10000, 784) #one image per row, the natural pytorch layout
truth = read("test_labels.u8")
reference = read("reference_predictions.u8")
batches = sorted({1 << k for k in range(args.max_log2 + 1)} | {10000})

rows = []
worst = 0.0
with torch.inference_mode():
    for benchmark in ("inference", "classify"):
        for batch in batches:
            index = torch.arange(batch, device=device) % 10000 #image b is test image b % 10000
            images = test_images[index]
            x = images.float() / 255
            run = (lambda: model_call(x)) if benchmark == "inference" else (lambda: classify(images))
            for _ in range(3):
                run()
            sync()
            start = time.perf_counter()
            run()
            sync()
            repeats = int(min(max(math.ceil(args.target_seconds / max(time.perf_counter() - start, 1e-9)), 1), 1_000_000))
            times = []
            for _ in range(args.trials):
                start = time.perf_counter()
                for _ in range(repeats):
                    run()
                sync() #gpu launches are asynchronous, so only a synchronize marks the end of the work
                times.append((time.perf_counter() - start) / repeats)
            seconds = statistics.median(times)
            predictions = run().argmax(dim=1).to(torch.uint8) if benchmark == "inference" else run()
            disagree = int((predictions != reference[index]).sum())
            correct = int((predictions == truth[index]).sum())
            worst = max(worst, disagree / batch)
            rows.append((benchmark, batch, seconds, disagree, correct))
            print(f"{benchmark:<9}  {implementation}  {label}  batch {batch:8d}  {seconds / batch * 1e9:12.3f} ns/image  "
                  f"disagree {disagree}  accuracy {correct / batch:.4f}")

with args.output.open("w") as stream:
    stream.write("benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,disagree,correct\n")
    for benchmark, batch, seconds, disagree, correct in rows:
        stream.write(f"{benchmark},{implementation},{label},{batch},{seconds:.6e},{seconds / batch * 1e9:.6e},{disagree},{correct}\n")
ok = worst <= 0.001 #a few near-tie images can flip with a different summation order; more means a bug
print(f"{'PASS' if ok else 'FAIL'} (at most {100 * worst:.4f}% of images disagree with the reference at any size), results in {args.output}")
raise SystemExit(0 if ok else 1)
