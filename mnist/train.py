import argparse
import gzip
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import onnx
import torch

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--hidden", type=int, default=128, help="hidden layer width (128 in the tensorflow quickstart)")
parser.add_argument("--epochs", type=int, default=5)
parser.add_argument("--batch", type=int, default=32, help="training batch size (the keras default)")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--device", default="cpu", help="training device; cpu repeats exactly on the same cpu model and thread count")
parser.add_argument("--data", type=Path, default=here / "data", help="folder with the four mnist .gz files")
parser.add_argument("--ponni-dir", type=Path, default=here.parent / "external" / "ponni")
parser.add_argument("--output-dir", type=Path, default=here / "generated")
args = parser.parse_args()

generator_dir = (args.ponni_dir / "src" / "generator").resolve()
if not (generator_dir / "kokkos_nn").is_dir():
    raise SystemExit(f"ponni generator not found at {generator_dir}; pass --ponni-dir")
sys.path.insert(0, str(generator_dir))
from kokkos_nn.export import export_module


def read_idx(path):
    data = gzip.open(path, "rb").read() #two zero bytes, type 8 (unsigned byte), rank, big-endian sizes, then the data
    if data[0] != 0 or data[1] != 0 or data[2] != 8:
        raise SystemExit(f"{path} is not an unsigned-byte idx file")
    dims = [int.from_bytes(data[4 + 4 * i:8 + 4 * i], "big") for i in range(data[3])]
    return np.frombuffer(data, dtype=np.uint8, offset=4 + 4 * data[3]).reshape(dims)


train_x = torch.from_numpy(read_idx(args.data / "train-images-idx3-ubyte.gz").reshape(-1, 784).copy())
train_y = torch.from_numpy(read_idx(args.data / "train-labels-idx1-ubyte.gz").astype(np.int64))
test_x = torch.from_numpy(read_idx(args.data / "t10k-images-idx3-ubyte.gz").reshape(-1, 784).copy())
test_y = torch.from_numpy(read_idx(args.data / "t10k-labels-idx1-ubyte.gz").astype(np.int64))
device = torch.device(args.device)
print(f"training on {device}: {len(train_x)} images, testing on {len(test_x)}")

torch.manual_seed(args.seed)
model = torch.nn.Sequential(torch.nn.Linear(784, args.hidden), torch.nn.ReLU(), torch.nn.Dropout(0.2),
                            torch.nn.Linear(args.hidden, 10)).to(device) #the tensorflow quickstart network
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.CrossEntropyLoss()
x, y = train_x.to(device), train_y.to(device)
order_generator = torch.Generator().manual_seed(args.seed)
for epoch in range(args.epochs):
    model.train()
    order = torch.randperm(len(x), generator=order_generator).to(device)
    for start in range(0, len(x), args.batch):
        index = order[start:start + args.batch]
        optimizer.zero_grad()
        loss = loss_fn(model(x[index].float() / 255), y[index])
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        accuracy = (model(test_x.to(device).float() / 255).argmax(dim=1) == test_y.to(device)).float().mean().item()
    print(f"epoch {epoch + 1}: last batch loss {loss.item():.4f}, test accuracy {accuracy:.4f}")
model = torch.nn.Sequential(model[0], model[1], model[3]).cpu().eval() #dropout does nothing at inference
with torch.no_grad():
    reference = model(test_x.float() / 255).argmax(dim=1)
print(f"exported network: 784 -> {args.hidden} relu -> 10, test accuracy {(reference == test_y).float().mean().item():.4f} (pytorch, cpu, float32)")

args.output_dir.mkdir(parents=True, exist_ok=True)
result = export_module(model, num_inputs=784, output_dir=args.output_dir, name="mnist") #also writes mnist_reference.txt
print(f"exported {result.model_path.name}: max |torch - onnxruntime| = {result.max_onnx_absolute_error:.2e}")
extra = result.model_path.with_name(result.model_path.name + ".data")
initializers = onnx.load(result.model_path, load_external_data=False).graph.initializer
if extra.exists() and all(t.data_location != onnx.TensorProto.EXTERNAL for t in initializers): #a leftover copy; the model holds all weights inline
    extra.unlink()
with (args.output_dir / "torch_mlp.txt").open("w") as stream:
    stream.write("activation relu\n")
    for layer in model:
        if isinstance(layer, torch.nn.Linear):
            stream.write(f"linear {layer.out_features} {layer.in_features}\n")
            for tensor in (layer.weight, layer.bias):
                stream.write(" ".join(f"{v:.9g}" for v in tensor.detach().reshape(-1).tolist()) + "\n") #9 digits keep float32 exact
test_x.numpy().astype(np.uint8).tofile(args.output_dir / "test_images.u8") #10000 x 784, one image per row
test_y.numpy().astype(np.uint8).tofile(args.output_dir / "test_labels.u8")
reference.numpy().astype(np.uint8).tofile(args.output_dir / "reference_predictions.u8")

env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(generator_dir), os.environ.get("PYTHONPATH")])))
subprocess.run([sys.executable, "-m", "kokkos_nn", "compile", result.model_path.name, "--output-dir", ".",
                "--model-name", "MnistModel", "--quiet"],
               check=True, env=env, cwd=result.model_path.parent) #relative paths keep machine paths out of the reports
print(f"generated {args.output_dir / 'MnistModel.hpp'} and {args.output_dir / 'weights.ponni'}")
