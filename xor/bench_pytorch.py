import argparse
import math
from pathlib import Path
import statistics
import time

import torch

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
parser.add_argument("--mode", choices=("eager", "compile"), default="eager")
parser.add_argument("--threads", type=int, default=0, help="cpu threads (0 keeps the pytorch default)")
parser.add_argument("--params", type=Path, default=here / "generated" / "torch_mlp.txt")
parser.add_argument("--output", type=Path, default=Path("pytorch.csv"))
parser.add_argument("--max-log2", type=int, default=24)
parser.add_argument("--target-seconds", type=float, default=0.1)
parser.add_argument("--trials", type=int, default=5)
args = parser.parse_args()

if args.threads > 0:
    torch.set_num_threads(args.threads)
device = torch.device(args.device)
label = "gpu" if args.device == "cuda" else "cpu"
implementation = f"pytorch {args.mode}"
sync = torch.cuda.synchronize if args.device == "cuda" else (lambda: None)

lines = args.params.read_text().splitlines() #"activation tanh", then for each layer: "linear out in", weights, biases
layers = []
for i in range(1, len(lines), 3):
    _, out_features, in_features = lines[i].split()
    linear = torch.nn.Linear(int(in_features), int(out_features))
    with torch.no_grad():
        linear.weight.copy_(torch.tensor([float(v) for v in lines[i + 1].split()]).reshape(linear.weight.shape))
        linear.bias.copy_(torch.tensor([float(v) for v in lines[i + 2].split()]))
    layers += [linear, torch.nn.Tanh()]
model = torch.nn.Sequential(*layers[:-1]).eval().to(device) #no activation after the output layer
step = lambda cur: (model(torch.stack((cur.roll(1, 0), cur.roll(-1, 0), cur.roll(-1, 1), cur.roll(1, 1)), dim=-1)
                          .reshape(-1, 4).float()).reshape(cur.shape) > 0).to(torch.uint8) #neighbors in ponni order: n, s, e, w
model_call = model
if args.mode == "compile":
    model_call = torch.compile(model, dynamic=True) #one compiled graph for all batch sizes
    step = torch.compile(step, dynamic=True)
print(f"{implementation} on {label}: torch {torch.__version__}, {torch.get_num_threads()} cpu threads")

rows = []
with torch.inference_mode():
    cases = [] #(benchmark, samples, call to time, wrong answers in its output)
    generator = torch.Generator(device=device).manual_seed(0)
    for k in range(args.max_log2 + 1):
        x = torch.randint(0, 2, (1 << k, 4), generator=generator, device=device).float()
        cases.append(("inference", 1 << k, lambda x=x: model_call(x),
                      lambda out, x=x: int(((out.squeeze(1) > 0) != (x.sum(dim=1).remainder(2) > 0.5)).sum())))
    previous_n = 0
    for k in range(args.max_log2 + 1):
        n = int(math.floor(2 ** (k / 2) + 0.5)) #n*n steps through roughly 2^k cells, as in bench_ponni
        if n == previous_n:
            continue
        previous_n = n
        cur = torch.randint(0, 2, (n, n), generator=generator, device=device, dtype=torch.uint8)
        exact = cur.roll(1, 0) ^ cur.roll(-1, 0) ^ cur.roll(-1, 1) ^ cur.roll(1, 1)
        cases.append(("automaton", n * n, lambda cur=cur: step(cur), lambda out, exact=exact: int((out != exact).sum())))

    for benchmark, samples, run, count_wrong in cases:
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
        wrong = count_wrong(run())
        rows.append((benchmark, samples, seconds, wrong))
        print(f"{benchmark:<9}  {implementation}  {label}  batch {samples:9d}  {seconds / samples * 1e9:10.3f} ns/sample  wrong {wrong}")

with args.output.open("w") as stream:
    stream.write("benchmark,implementation,device,batch,seconds_per_call,ns_per_sample,wrong\n")
    for benchmark, samples, seconds, wrong in rows:
        stream.write(f"{benchmark},{implementation},{label},{samples},{seconds:.6e},{seconds / samples * 1e9:.6e},{wrong}\n")
total_wrong = sum(row[3] for row in rows)
print(f"{'FAIL' if total_wrong else 'PASS'} ({total_wrong} wrong answers in total), results in {args.output}")
raise SystemExit(1 if total_wrong else 0)
