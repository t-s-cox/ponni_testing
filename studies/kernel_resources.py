import argparse
from pathlib import Path
import re
import subprocess

kernels = { #label -> parts that must all be in the mangled kernel name
    "levels": {f"level {n}": [f"WorkspaceLevelsL{n}If", "11infer_batch", "ParallelFor"] for n in range(1, 6)},
    "xor": {
        "fp64 infer_batch": ["Xor4ModelIdN", "11infer_batch", "ParallelFor"],
        "fp32 infer_batch": ["Xor4ModelIfN", "11infer_batch", "ParallelFor"],
        "fp16 infer_batch_half2": ["Xor4ModelIfN", "17infer_batch_half2"],
        "fp64 automaton infer_one": ["12network_stepIdE"],
        "fp32 automaton infer_one": ["12network_stepIfE"],
    },
    "mnist": {
        "fp64 infer_batch": ["MnistModelIdN", "11infer_batch", "ParallelFor"],
        "fp32 infer_batch": ["MnistModelIfN", "11infer_batch", "ParallelFor"],
        "fp16 infer_batch_half2": ["MnistModelIfN", "17infer_batch_half2"],
        "fp64 classify infer_one": ["13classify_stepIdE"],
        "fp32 classify infer_one": ["13classify_stepIfE"],
    },
}
parser = argparse.ArgumentParser()
parser.add_argument("binary", type=Path)
parser.add_argument("kind", choices=sorted(kernels))
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()

text = subprocess.run(["cuobjdump", "-res-usage", str(args.binary)], check=True, capture_output=True, text=True).stdout
found = re.findall(r"Function (\S+):\s*\n\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", text)
rows = ["kernel,registers,stack_bytes,shared_bytes,local_bytes"]
for label, parts in kernels[args.kind].items():
    matches = [f for f in found if all(part in f[0] for part in parts)]
    if not matches:
        print(f"{label}: no matching kernel in {args.binary}")
        continue
    _, registers, stack, shared, local = max(matches, key=lambda f: int(f[1])) #several instantiations can match; keep the largest
    rows.append(f"{label},{registers},{stack},{shared},{local}")
    print(f"{label}: {registers} registers, {stack} bytes of stack per thread")
args.output.write_text("\n".join(rows) + "\n")
