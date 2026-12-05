import argparse
import itertools
from pathlib import Path

import numpy as np

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--output-dir", type=Path, default=here / "generated" / "references")
args = parser.parse_args()
args.output_dir.mkdir(parents=True, exist_ok=True)

for network in ("xor", "mnist"):
    generated = here.parent / network / "generated"
    lines = (generated / "torch_mlp.txt").read_text().splitlines()
    activation = {"tanh": np.tanh, "relu": lambda v: np.maximum(v, 0.0)}[lines[0].split()[1]]
    if network == "xor":
        inputs = np.array(list(itertools.product((0.0, 1.0), repeat=4))) #all 16 inputs, last bit fastest
    else:
        images = np.fromfile(generated / "test_images.u8", dtype=np.uint8).reshape(-1, 784)
        inputs = images.astype(np.float64) / 255.0
    x = inputs
    for i in range(1, len(lines), 3): #float64 forward pass with the exact float32 weights that all implementations use
        _, out_features, in_features = lines[i].split()
        weight = np.array(lines[i + 1].split(), dtype=np.float32).astype(np.float64).reshape(int(out_features), int(in_features))
        bias = np.array(lines[i + 2].split(), dtype=np.float32).astype(np.float64)
        x = x @ weight.T + bias
        if i + 3 < len(lines):
            x = activation(x)
    if network == "xor":
        inputs.astype(np.float64).tofile(args.output_dir / "xor_inputs.f64")
        x[:, 0].tofile(args.output_dir / "xor_logits.f64")
        correct = int(((x[:, 0] > 0) == (inputs.sum(axis=1) % 2 == 1)).sum())
        print(f"xor: 16 patterns, float64 reference gets {correct}/16, smallest |logit| {np.abs(x[:, 0]).min():.3f}")
    else:
        predictions = x.argmax(axis=1).astype(np.uint8)
        x.tofile(args.output_dir / "mnist_logits.f64") #10000 x 10, one image per row
        predictions.tofile(args.output_dir / "mnist_predictions.u8")
        labels = np.fromfile(generated / "test_labels.u8", dtype=np.uint8)
        print(f"mnist: {len(images)} test images, float64 reference accuracy {(predictions == labels).mean():.4f}")
