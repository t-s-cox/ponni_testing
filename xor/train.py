import argparse
import itertools
import os
from pathlib import Path
import subprocess
import sys

import torch

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--hidden", type=int, default=8, help="hidden layer width")
parser.add_argument("--seed", type=int, default=0, help="pytorch seed for the initial weights")
parser.add_argument("--steps", type=int, default=3000, help="adam steps on the 16-row truth table")
parser.add_argument("--min-margin", type=float, default=2.0, help="smallest accepted |logit|")
parser.add_argument("--ponni-dir", type=Path, default=here.parent / "external" / "ponni")
parser.add_argument("--output-dir", type=Path, default=here / "generated")
args = parser.parse_args()

generator_dir = (args.ponni_dir / "src" / "generator").resolve()
if not (generator_dir / "kokkos_nn").is_dir():
    raise SystemExit(f"ponni generator not found at {generator_dir}; pass --ponni-dir")
sys.path.insert(0, str(generator_dir))
from kokkos_nn.export import export_module

inputs = torch.tensor(list(itertools.product((0., 1.), repeat=4)))
targets = inputs.sum(dim=1, keepdim=True).remainder(2)
torch.manual_seed(args.seed)
model = torch.nn.Sequential(torch.nn.Linear(4, args.hidden), torch.nn.Tanh(), torch.nn.Linear(args.hidden, 1))
optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
loss_fn = torch.nn.BCEWithLogitsLoss() #the output is a logit: logit > 0 means parity 1
for _ in range(args.steps):
    optimizer.zero_grad()
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()

model.eval()
with torch.no_grad():
    logits = model(inputs)
print(f"final loss {loss.item():.3e}")
print(" n s e w | logit      -> parity")
for bits, logit in zip(inputs.tolist(), logits.squeeze(1).tolist()):
    print(" " + " ".join(str(int(b)) for b in bits) + f" | {logit:+.6f} -> {int(logit > 0)}")
margin = torch.where(targets > 0.5, logits, -logits).min().item() #distance of the worst case from the decision boundary
if margin < args.min_margin:
    raise SystemExit(f"worst logit margin {margin:.3f} is below {args.min_margin}; try another --seed or a larger --hidden")

result = export_module(model, num_inputs=4, output_dir=args.output_dir, name="xor4") #also writes xor4_reference.txt
print(f"exported {result.model_path.name}: max |torch - onnxruntime| = {result.max_onnx_absolute_error:.2e}")
empty = result.model_path.with_name(result.model_path.name + ".data")
if empty.exists() and empty.stat().st_size == 0: #the exporter leaves an empty file; the weights are inline
    empty.unlink()
with (args.output_dir / "torch_mlp.txt").open("w") as stream:
    stream.write("activation tanh\n")
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            stream.write(f"linear {layer.out_features} {layer.in_features}\n")
            for tensor in (layer.weight, layer.bias):
                stream.write(" ".join(f"{v:.9g}" for v in tensor.detach().reshape(-1).tolist()) + "\n") #9 digits keep float32 exact

env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(generator_dir), os.environ.get("PYTHONPATH")])))
subprocess.run([sys.executable, "-m", "kokkos_nn", "compile", result.model_path.name, "--output-dir", ".",
                "--model-name", "Xor4Model", "--quiet"],
               check=True, env=env, cwd=result.model_path.parent) #relative paths keep machine paths out of the reports
print(f"generated {args.output_dir / 'Xor4Model.hpp'} and {args.output_dir / 'weights.ponni'}")
