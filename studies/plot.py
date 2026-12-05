import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter

single, double = 3.5, 7.16 #ieee column widths in inches
ink, muted, grid = "#0b0b0b", "#52514e", "#dcdbd5"
precisions = ["fp64", "fp32", "fp16"]
precision_style = {"fp64": ("#2a78d6", "s"), "fp32": ("#eb6834", "o"), "fp16": ("#1baf7a", "^")} #a marker each for grayscale print
precision_label = {"fp64": "FP64", "fp32": "FP32", "fp16": "FP16"}
level_colors = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"] #ordinal blue ramp
level_markers = ["o", "s", "^", "D", "v"]
device_label = {"cpu": "CPU", "gpu": "GPU"}
network_label = {"xor": "XOR (4-8-1)", "mnist": "MNIST (784-128-10)"}

parser = argparse.ArgumentParser()
parser.add_argument("results_dir", type=Path)
parser.add_argument("--cpu", default="CPU")
parser.add_argument("--gpu", default="GPU")
args = parser.parse_args()
results = args.results_dir
plt.rcParams.update({ #ieee style: helvetica-metric font at 8-9 pt, embedded truetype fonts, thin lines, inward ticks
    "font.family": "Nimbus Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic",
    "mathtext.bf": "Nimbus Sans:bold", "mathtext.sf": "Nimbus Sans", "mathtext.cal": "Nimbus Sans", "mathtext.tt": "Nimbus Mono PS",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.linewidth": 0.6, "lines.linewidth": 1.0, "lines.markersize": 3.6,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": grid, "grid.linewidth": 0.4,
    "legend.frameon": False, "legend.handlelength": 2.4, "savefig.dpi": 600,
})


def load(pattern):
    rows = []
    for path in sorted(results.glob(pattern)):
        with path.open() as stream:
            for row in csv.DictReader(stream):
                for key, value in row.items():
                    try:
                        row[key] = float(value) if any(c in value for c in ".e") else int(value)
                    except (ValueError, TypeError):
                        pass
                rows.append(row)
    return rows


def save(fig, name):
    fig.savefig(results / f"{name}.pdf")
    fig.savefig(results / f"{name}.png", dpi=600)
    plt.close(fig)


levels = load("levels_*pu.csv")
info = load("levels_info.csv")
resources = {r["kernel"]: r for r in load("resources_levels.csv")}
rows = load("precision_*.csv")
accuracy = load("accuracy_*.csv")
tensor_cores = {(r["network"], r["precision"], r["device"]) for r in accuracy
                if r["implementation"].startswith("pytorch") and r["tensor_cores"] == "yes"}
main_figure = lambda network, is_ponni, precision, device: is_ponni or (network, precision, device) not in tensor_cores

best = {}
if levels:
    fig, axes = plt.subplots(1, 2, figsize=(double, 2.7), layout="constrained")
    for ax, device, letter in zip(axes, ("cpu", "gpu"), "ab"):
        for level in range(1, 6):
            points = sorted((r["batch"], r["ns_per_sample"]) for r in levels if r["level"] == level and r["device"] == device)
            if points:
                ax.plot(*zip(*points), color=level_colors[level - 1], marker=level_markers[level - 1], markevery=2, label=f"Level {level}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, numticks=12))
            axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
            axis.set_major_formatter(LogFormatterMathtext())
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("Batch size (samples)")
        if device == "cpu":
            ax.set_ylabel("Time per sample (ns)")
        ax.set_title(f"({letter}) {device_label[device]}", loc="left")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5)
    save(fig, "levels_sweep")

    for r in levels:
        best[(r["device"], r["level"])] = min(best.get((r["device"], r["level"]), float("inf")), r["ns_per_sample"])
    fig, ax = plt.subplots(figsize=(single, 2.4), layout="constrained")
    for device, color, marker, style in (("cpu", "#2a78d6", "o", "-"), ("gpu", "#eb6834", "s", "--")):
        if (device, 1) in best:
            ax.plot(range(1, 6), [best[(device, level)] / best[(device, 1)] for level in range(1, 6)], color=color, marker=marker,
                    linestyle=style, label=device_label[device])
    ax.axhline(1.0, color=muted, linewidth=0.6)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Workspace-reduction level")
    ax.set_ylabel("Best time per sample / level 1")
    ax.legend(loc="upper left")
    save(fig, "levels_best")

if rows:
    #name, panel rows of (network, benchmark, device), which runs to show, legend entries, figure height, ponni/pytorch legend pairs
    figures = [
        ("precision_inference", [[("xor", "inference", "cpu"), ("xor", "inference", "gpu")], [("mnist", "inference", "cpu"), ("mnist", "inference", "gpu")]],
         main_figure, [(True, "fp64", "PONNI FP64"), (True, "fp32", "PONNI FP32"), (True, "fp16", "PONNI FP16 (GPU)"),
                       (False, "fp64", "PyTorch FP64 (CPU)"), (False, "fp32", "PyTorch FP32")], 4.6, True),
        ("precision_application", [[("xor", "automaton", "cpu"), ("xor", "automaton", "gpu")], [("mnist", "classify", "cpu"), ("mnist", "classify", "gpu")]],
         main_figure, [(True, "fp64", "PONNI FP64"), (True, "fp32", "PONNI FP32"), (False, "fp64", "PyTorch FP64 (CPU)"),
                       (False, "fp32", "PyTorch FP32")], 4.6, True),
        ("supplementary_tensor_cores", [[("xor", "inference", "gpu"), ("xor", "automaton", "gpu")], [("mnist", "inference", "gpu"), ("mnist", "classify", "gpu")]],
         lambda *_: True, [(True, "fp64", "PONNI FP64"), (True, "fp32", "PONNI FP32"), (True, "fp16", "PONNI FP16"),
                           (False, "fp64", "PyTorch FP64 (tensor cores)"), (False, "fp32", "PyTorch FP32"),
                           (False, "fp16", "PyTorch FP16 (tensor cores)")], 4.6, True),
        ("precision_gpu", [[("xor", "inference", "gpu"), ("mnist", "inference", "gpu")]],
         main_figure, [(True, "fp64", "PONNI FP64"), (True, "fp32", "PONNI FP32"), (True, "fp16", "PONNI FP16"),
                       (False, "fp32", "PyTorch FP32")], 2.8, False),
    ]
    for name, panels, include, entries, height, paired in figures:
        fig, axes = plt.subplots(len(panels), len(panels[0]), figsize=(double, height), layout="constrained", squeeze=False)
        letters = iter("abcd")
        for row, panel_row in enumerate(panels):
            for col, (network, benchmark, device) in enumerate(panel_row):
                ax = axes[row][col]
                keys = sorted({(r["implementation"].startswith("ponni"), r["precision"]) for r in rows
                               if r["network"] == network and r["benchmark"] == benchmark and r["device"] == device},
                              key=lambda k: (not k[0], precisions.index(k[1])))
                for is_ponni, precision in keys: #solid for ponni, dashed and hollow for pytorch
                    if include(network, is_ponni, precision, device):
                        points = sorted((r["batch"], r["ns_per_sample"]) for r in rows if r["network"] == network and r["benchmark"] == benchmark
                                        and r["device"] == device and r["precision"] == precision and r["implementation"].startswith("ponni") == is_ponni)
                        color, marker = precision_style[precision]
                        ax.plot(*zip(*points), color=color, marker=marker, markevery=3, linestyle="-" if is_ponni else "--",
                                markerfacecolor=color if is_ponni else "white", markeredgecolor=color)
                ax.set_xscale("log")
                ax.set_yscale("log")
                for axis in (ax.xaxis, ax.yaxis):
                    axis.set_major_locator(LogLocator(base=10, numticks=12))
                    axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
                    axis.set_major_formatter(LogFormatterMathtext())
                    axis.set_minor_formatter(NullFormatter())
                unit = "cells" if benchmark == "automaton" else ("images" if network == "mnist" else "samples")
                ax.set_xlabel(f"Batch size ({unit})")
                if col == 0:
                    ax.set_ylabel("Time per sample (ns)")
                what = {"inference": "inference", "automaton": "automaton step", "classify": "classification"}[benchmark]
                ax.set_title(f"({next(letters)}) {network_label[network]} {what}, {device_label[device]}", loc="left")
        handles = []
        for is_ponni, precision, text in entries:
            color, marker = precision_style[precision]
            handles.append(Line2D([], [], color=color, marker=marker, linestyle="-" if is_ponni else "--",
                                  markerfacecolor=color if is_ponni else "white", markeredgecolor=color, label=text))
        if paired: #legends fill column by column, so pairs put a ponni row over a pytorch row
            ponni = [h for h in handles if h.get_label().startswith("PONNI")]
            pytorch = [h for h in handles if not h.get_label().startswith("PONNI")]
            columns = max(len(ponni), len(pytorch))
            blank = Line2D([], [], linestyle="none", label=" ")
            ponni += [blank] * (columns - len(ponni))
            pytorch += [blank] * (columns - len(pytorch))
            handles = [h for pair in zip(ponni, pytorch) for h in pair]
        else:
            columns = len(handles)
        fig.legend(handles=handles, loc="outside upper center", ncol=columns)
        save(fig, name)

if accuracy:
    fig, axes = plt.subplots(1, 4, figsize=(double, 2.9), layout="constrained", width_ratios=[2.6, 0.55, 2.6, 1.15])
    floor = 1e-17
    for ax, column, network, letter in ((axes[0], axes[1], "xor", "a"), (axes[2], axes[3], "mnist", "b")):
        shown = [r for r in accuracy if r["network"] == network
                 and main_figure(network, r["implementation"].startswith("ponni"), r["precision"], r["device"])]
        shown.sort(key=lambda r: (not r["implementation"].startswith("ponni"), precisions.index(r["precision"]), r["device"]))
        labels = []
        for y, r in enumerate(shown):
            is_ponni = r["implementation"].startswith("ponni")
            color, marker = precision_style[r["precision"]]
            ax.plot([max(r["max_abs_error"], floor)], [y], linestyle="none", marker=marker, markersize=4.5, color=color,
                    markerfacecolor=color if is_ponni else "white", markeredgecolor=color)
            score = (f"{round(r['accuracy'] * r['samples'])}/{r['samples']}" if network == "xor"
                     else f"{100 * r['accuracy']:.2f}% ({r['disagree_vs_fp64']})")
            column.text(0.0, y, score, va="center", ha="left", fontsize=8, color=ink)
            labels.append(f"{'PONNI' if is_ponni else 'PyTorch'} {precision_label[r['precision']]} {device_label[r['device']]}")
        ax.set_yticks(range(len(shown)), labels)
        ax.set_ylim(len(shown) - 0.5, -0.5)
        ax.set_xscale("log")
        ax.set_xlim(floor / 3, 10)
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=7))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(), numticks=7))
        ax.xaxis.set_major_formatter(LogFormatterMathtext())
        ax.grid(False, axis="y")
        ax.set_xlabel("Max |logit error| vs FP64")
        ax.set_title(f"({letter}) {network_label[network]}", loc="left")
        column.set_ylim(len(shown) - 0.5, -0.5)
        column.set_xlim(0, 1)
        column.axis("off")
        column.set_title("Correct" if network == "xor" else "Accuracy\n(≠ FP64)", loc="left", fontsize=8)
    save(fig, "precision_accuracy")

hardware = f"CPU: {args.cpu}; GPU: {args.gpu}"
(results / "captions.md").write_text("\n".join([
    "# Figure captions", "",
    f"**Fig. levels_sweep.** Inference time per sample of PONNI's WorkspaceLevels test network (12 inputs, 4 outputs, "
    f"eleven tanh dense layers with two shared branches) compiled at workspace-reduction levels 1-5, against batch size. "
    f"(a) CPU, (b) GPU. FP32 infer_batch; median of 5 trials. {hardware}.", "",
    "**Fig. levels_best.** Fastest time per sample (over batch sizes) at each level, relative to level 1. "
    "Levels 1-5 store 66, 66, 63, 61 and 36 floats per sample and add 0, 0, 0, 360 and 960 multiply-adds per sample.", "",
    "**Fig. precision_inference.** Inference time per sample against batch size for PONNI at FP64, FP32 and FP16 "
    "(infer_batch_half2, GPU only) and PyTorch eager at FP64 (CPU) and FP32. No run in this figure uses tensor cores. "
    f"(a) XOR, CPU; (b) XOR, GPU; (c) MNIST, CPU; (d) MNIST, GPU. {hardware}.", "",
    "**Fig. precision_application.** Time per sample of the full application step: the XOR cellular-automaton step "
    "(gather four neighbors, network, threshold) and MNIST classification (scale raw pixels, network, argmax). PONNI runs "
    "infer_one inside one kernel; PyTorch runs eager tensor operations. FP16 is absent because PONNI's infer_one has no FP16 form.", "",
    "**Fig. precision_accuracy.** Largest absolute logit error against a float64 NumPy reference that uses the same "
    "float32 weights, over all 16 XOR inputs (a) and the 10,000 MNIST test images (b). The columns give the XOR inputs "
    "classified correctly, and MNIST test accuracy with, in parentheses, the number of predictions that differ from the "
    "float64 reference. Runs on tensor cores are listed in summary.md only.", "",
    "**Fig. supplementary_tensor_cores.** GPU results including PyTorch FP64 and FP16, whose matrix multiplies run on "
    "the A100's tensor cores (cuBLAS/CUTLASS tensorop kernels; PyTorch has no switch to avoid them). PONNI never uses tensor cores.", "",
    "**Fig. precision_gpu.** GPU panels of precision_inference, for slides: (a) XOR, (b) MNIST.", "",
]))

lines = ["# Study summary", "", hardware, "", "## Workspace-reduction levels (WorkspaceLevels network, FP32)", "",
         "| level | floats per sample | extra multiply-adds | GPU registers | GPU stack bytes | best CPU ns | best GPU ns |",
         "|---|---|---|---|---|---|---|"]
for row in info:
    level = row["level"]
    resource = resources.get(f"level {level}", {})
    cpu_best, gpu_best = best.get(("cpu", level)), best.get(("gpu", level))
    lines.append(f"| {level} | {row['workspace_floats']} | {row['extra_madds']} | {resource.get('registers', 'n/a')} | "
                 f"{resource.get('stack_bytes', 'n/a')} | {f'{cpu_best:.4g}' if cpu_best else 'n/a'} | {f'{gpu_best:.4g}' if gpu_best else 'n/a'} |")
lines += ["", f"Largest output difference from level 1 at any level, batch or device: {max((r['max_diff_vs_level1'] for r in levels), default=0):.3g}", "",
          "## Precision: fastest time per sample (ns)", "",
          "| network | benchmark | implementation | precision | CPU | GPU |", "|---|---|---|---|---|---|"]
for network, benchmark in (("xor", "inference"), ("xor", "automaton"), ("mnist", "inference"), ("mnist", "classify")):
    for prefix, name in (("ponni", "PONNI"), ("pytorch", "PyTorch eager")):
        for precision in precisions:
            cpu_best, gpu_best = (min((r["ns_per_sample"] for r in rows if r["network"] == network and r["benchmark"] == benchmark
                                       and r["implementation"].startswith(prefix) and r["precision"] == precision and r["device"] == d), default=None)
                                  for d in ("cpu", "gpu"))
            if cpu_best is None and gpu_best is None:
                continue
            tensor = " (TC)" if prefix == "pytorch" and (network, precision, "gpu") in tensor_cores else ""
            lines.append(f"| {network} | {benchmark} | {name} | {precision_label[precision]} | "
                         f"{f'{cpu_best:.4g}' if cpu_best else '-'} | {f'{gpu_best:.4g}{tensor}' if gpu_best else '-'} |")
lines += ["", "TC: this GPU run's matrix multiplies used tensor cores (CPU runs never do).", "",
          "## Accuracy against the float64 reference", "",
          "| network | implementation | precision | device | samples | accuracy | differ from FP64 | max abs error | mean abs error | tensor cores |",
          "|---|---|---|---|---|---|---|---|---|---|"]
for r in sorted(accuracy, key=lambda r: (r["network"], r["implementation"], precisions.index(r["precision"]), r["device"])):
    lines.append(f"| {r['network']} | {r['implementation']} | {precision_label[r['precision']]} | {r['device']} | {r['samples']} | "
                 f"{r['accuracy']:.4f} | {r['disagree_vs_fp64']} | {r['max_abs_error']:.3g} | {r['mean_abs_error']:.3g} | {r['tensor_cores']} |")
(results / "summary.md").write_text("\n".join(lines) + "\n")
print(f"wrote figures, captions.md and summary.md to {results}")
