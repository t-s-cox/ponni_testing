import argparse
import csv
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, NullFormatter

single, double = 3.5, 7.16 #ieee column widths in inches
ink, grid = "#0b0b0b", "#dcdbd5"
implementations = [ #key, label, color, marker, line style
    ("ponni infer_batch", "PONNI infer_batch", "#2a78d6", "o", "-"),
    ("ponni infer_one", "PONNI infer_one", "#eb6834", "s", "-"),
    ("pytorch eager", "PyTorch eager", "#1baf7a", "^", "--"),
    ("pytorch compile", "PyTorch torch.compile", "#eda100", "D", "-."),
    ("libtorch", "LibTorch", "#e87ba4", "v", ":"),
]
devices = [("cpu", "CPU"), ("gpu", "GPU")]
benchmarks = {"inference": ("image", "Batch size (images)"), "classify": ("image", "Batch size (images)")}

parser = argparse.ArgumentParser()
parser.add_argument("results_dir", type=Path)
parser.add_argument("--cpu", default="CPU", help="cpu name for the captions")
parser.add_argument("--gpu", default="GPU", help="gpu name for the captions")
parser.add_argument("--network", default="784→128→10 ReLU MLP (MNIST)", help="network for the summary")
args = parser.parse_args()
results = args.results_dir
cpu, gpu = (re.sub(r"\s+", " ", re.sub(r"\s*CPU\s*@\s*[\d.]+\s*GHz", "", re.sub(r"\((R|TM)\)", "", name))).strip()
            for name in (args.cpu, args.gpu))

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

rows = []
for path in sorted(results.glob("*.csv")):
    with path.open() as stream:
        for row in csv.DictReader(stream):
            rows.append(dict(row, batch=int(row["batch"]), seconds_per_call=float(row["seconds_per_call"]),
                             ns_per_sample=float(row["ns_per_sample"]), disagree=int(row["disagree"]),
                             correct=int(row["correct"])))
if not rows:
    raise SystemExit(f"no csv results in {results}")

for benchmark, (unit, xlabel) in benchmarks.items():
    fig, axes = plt.subplots(1, 2, figsize=(double, 2.8), layout="constrained")
    handles = {}
    for ax, (device, device_label), letter in zip(axes, devices, "ab"):
        for key, label, color, marker, style in implementations:
            points = sorted((r["batch"], r["ns_per_sample"]) for r in rows
                            if r["benchmark"] == benchmark and r["implementation"] == key and r["device"] == device)
            if points:
                hollow = key == "ponni infer_one" #hollow, so it stays visible where it overlaps infer_batch
                (handles[label],) = ax.plot(*zip(*points), color=color, marker=marker, linestyle=style, markevery=3,
                                            markersize=4.6 if hollow else 3.6, markerfacecolor="white" if hollow else color,
                                            markeredgecolor=color, zorder=1.5 if hollow else 2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(base=10, numticks=12))
            axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
            axis.set_major_formatter(LogFormatterMathtext())
            axis.set_minor_formatter(NullFormatter())
        ax.set_xlabel(xlabel)
        if device == "cpu":
            ax.set_ylabel(f"Time per {unit} (ns)")
        ax.set_title(f"({letter}) {device_label}", loc="left")
    ordered = [label for _, label, _, _, _ in implementations if label in handles]
    fig.legend([handles[label] for label in ordered], ordered, loc="outside upper center", ncol=len(ordered))
    for extension in ("pdf", "png"):
        fig.savefig(results / f"{benchmark}_sweep.{extension}", dpi=600)
    plt.close(fig)

    present = [impl for impl in implementations if any(r["benchmark"] == benchmark and r["implementation"] == impl[0] for r in rows)]
    fig, ax = plt.subplots(figsize=(single, 0.75 + 0.3 * len(present)), layout="constrained")
    plotted = []
    for y, (key, _, _, _, _) in enumerate(present):
        for device, marker, face in (("cpu", "o", "white"), ("gpu", "s", ink)):
            times = [r["ns_per_sample"] for r in rows if r["benchmark"] == benchmark and r["implementation"] == key and r["device"] == device]
            if times:
                plotted.append(min(times))
                ax.plot([min(times)], [y], linestyle="none", marker=marker, markersize=4.5, markerfacecolor=face, markeredgecolor=ink)
    ax.set_yticks(range(len(present)), [label for _, label, _, _, _ in present])
    ax.set_ylim(len(present) - 0.5, -0.5)
    ax.set_xscale("log")
    ax.set_xlim(min(plotted) / 2.5, max(plotted) * 2.5) #keep the markers clear of the frame
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=8))
    ax.xaxis.set_major_formatter(LogFormatterMathtext())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(False, axis="y")
    ax.set_xlabel(f"Fastest time per {unit} (ns)")
    fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markerfacecolor="white", markeredgecolor=ink, label="CPU"),
                        Line2D([], [], linestyle="none", marker="s", markerfacecolor=ink, markeredgecolor=ink, label="GPU")],
               loc="outside upper center", ncol=2)
    for extension in ("pdf", "png"):
        fig.savefig(results / f"{benchmark}_best.{extension}", dpi=600)
    plt.close(fig)

test_rows = [r for r in rows if r["batch"] == 10000]
total_disagree = sum(r["disagree"] for r in test_rows)
lines = ["# Benchmark summary", "", f"- network: {args.network}", f"- cpu: {cpu}", f"- gpu: {gpu}",
         f"- test-set predictions that differ from the PyTorch reference, summed over all runs: {total_disagree}", ""]
for benchmark in benchmarks:
    lines += [f"## {benchmark}", "", "| implementation | device | fastest ns/image | at batch | batch-1 time per call | test accuracy |",
              "|---|---|---|---|---|---|"]
    for key, label, _, _, _ in implementations:
        for device, device_label in devices:
            points = [r for r in rows if r["benchmark"] == benchmark and r["implementation"] == key and r["device"] == device]
            if points:
                best = min(points, key=lambda r: r["ns_per_sample"])
                single_batch = [r for r in points if r["batch"] == 1]
                test = [r for r in points if r["batch"] == 10000]
                latency = f"{single_batch[0]['seconds_per_call'] * 1e6:.1f} µs" if single_batch else "n/a"
                accuracy = f"{test[0]['correct'] / 10000:.4f}" if test else "n/a"
                lines.append(f"| {label} | {device_label} | {best['ns_per_sample']:.4g} | {best['batch']:,} | {latency} | {accuracy} |")
    lines.append("")
(results / "summary.md").write_text("\n".join(lines))
hardware = f"CPU: {cpu}; GPU: {gpu}"
(results / "captions.md").write_text("\n".join([
    "# Figure captions", "",
    "**inference_sweep.** Inference time per image of the 784-128-10 ReLU MNIST network (TensorFlow quickstart "
    f"architecture) against batch size, on normalized test images already on the device; median of 5 trials. "
    f"(a) CPU, (b) GPU. {hardware}.", "",
    "**inference_best.** Fastest time per image over all batch sizes for each implementation; open circles CPU, filled squares GPU.", "",
    "**classify_sweep.** Time per image of full classification (raw pixels scaled by 1/255, network, argmax) against "
    f"batch size. PONNI runs infer_one inside one kernel. (a) CPU, (b) GPU. {hardware}.", "",
    "**classify_best.** Fastest time per image over all batch sizes for each implementation.", ""]))
print(f"wrote figures, captions.md and summary.md to {results} ({total_disagree} test-set predictions differ from PyTorch)")
