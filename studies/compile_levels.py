import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import onnx

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("--ponni-dir", type=Path, default=here.parent / "external" / "ponni")
parser.add_argument("--output-dir", type=Path, default=here / "generated" / "levels")
args = parser.parse_args()

generator_dir = (args.ponni_dir / "src" / "generator").resolve()
sys.path.insert(0, str(generator_dir))
from kokkos_nn.export import export_module, make_functionality_models

args.output_dir.mkdir(parents=True, exist_ok=True)
module, num_inputs = make_functionality_models()["workspace_levels"] #the ponni test network for workspace reduction
model_path = export_module(module, num_inputs=num_inputs, output_dir=args.output_dir, name="workspace_levels").model_path
extra = model_path.with_name(model_path.name + ".data")
initializers = onnx.load(model_path, load_external_data=False).graph.initializer
if extra.exists() and all(t.data_location != onnx.TensorProto.EXTERNAL for t in initializers): #a leftover copy; the model holds all weights inline
    extra.unlink()

env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, [str(generator_dir), os.environ.get("PYTHONPATH")])))
rows = ["level,workspace_floats,extra_madds,stored,streamed,recomputed"]
for level in range(1, 6):
    out = args.output_dir / f"L{level}"
    out.mkdir(exist_ok=True)
    subprocess.run([sys.executable, "-m", "kokkos_nn", "compile", "../" + model_path.name, "--output-dir", ".",
                    "--model-name", f"WorkspaceLevelsL{level}", "--workspace-reduction-aggressiveness", str(level), "--quiet"],
                   check=True, env=env, cwd=out) #relative paths keep machine paths out of the reports
    header = (out / f"WorkspaceLevelsL{level}.hpp").read_text()
    workspace = int(header.split("sample_local_workspace_elements = ")[1].split(";")[0])
    schedule = json.loads((out / "optimization_report.json").read_text())["dense_chain_schedule"]
    actions = [d["action"] for d in schedule["decisions"]]
    rows.append(f"{level},{workspace},{schedule['recompute_extra_madds']},{actions.count('materialize') + actions.count('retain')},"
                f"{actions.count('stream')},{actions.count('recompute')}")
    print(f"level {level}: {workspace} floats per sample, {schedule['recompute_extra_madds']} extra multiply-adds")
(args.output_dir / "levels_info.csv").write_text("\n".join(rows) + "\n")
