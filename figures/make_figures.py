import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter

here = Path(__file__).resolve().parent
root = here.parent
output = here / "output"
single = 3.5 #ieee single-column width in inches
ink, muted, grid = "#0b0b0b", "#52514e", "#dcdbd5"
ponni_color, pytorch_color = "#2a78d6", "#1baf7a"
peak_fp32 = 19.5e12 #a100 80gb pcie, nvidia a100 datasheet: fp32 19.5 tflops (no tensor cores)
bandwidth = 1935e9 #a100 80gb pcie, nvidia a100 datasheet: 1,935 gb/s
networks = { #name -> (multiply-adds per sample, necessary fp32 bytes per sample: inputs read and outputs written)
    "XOR 4-8-1": (4 * 8 + 8 * 1, 4 * (4 + 1)),
    "WorkspaceLevels": (2090, 4 * (12 + 4)),
    "MNIST 784-128-10": (784 * 128 + 128 * 10, 4 * (784 + 10)),
}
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


def best_ns(path, **match):
    with path.open() as stream:
        times = [float(r["ns_per_sample"]) for r in csv.DictReader(stream) if all(r[k] == v for k, v in match.items())]
    if not times:
        raise SystemExit(f"no rows matching {match} in {path}")
    return min(times)


points = [ #fastest gpu fp32 inference: (network, implementation, ns per sample, label position)
    ("XOR 4-8-1", "PONNI", best_ns(root / "xor/results/18731127/ponni_gpu.csv", benchmark="inference", implementation="ponni infer_batch"),
     (1.18, 1.0, "left", "center")),
    ("XOR 4-8-1", "PyTorch", best_ns(root / "xor/results/18731127/pytorch_eager_gpu.csv", benchmark="inference"), (1.18, 1.0, "left", "center")),
    ("WorkspaceLevels", "PONNI", best_ns(root / "studies/results/20325212/levels_gpu.csv", level="3"), "leader"),
    ("MNIST 784-128-10", "PONNI", best_ns(root / "mnist/results/18736008/ponni_gpu.csv", benchmark="inference", implementation="ponni infer_batch"),
     (1.18, 1.0, "left", "center")),
    ("MNIST 784-128-10", "PyTorch", best_ns(root / "mnist/results/18736008/pytorch_eager_gpu.csv", benchmark="inference"), (1.0, 0.8, "center", "top")),
]
fig, ax = plt.subplots(figsize=(single, 2.6), layout="constrained")
intensity = np.logspace(-1, 3, 400)
ax.plot(intensity, np.minimum(peak_fp32, bandwidth * intensity) / 1e12, color=ink, linewidth=1.1, zorder=2)
ax.text(300, peak_fp32 / 1e12 * 1.12, "FP32 peak 19.5 TFLOP/s", ha="right", va="bottom", fontsize=8, color=ink)
table = []
for network, implementation, ns, place in points:
    madds, nbytes = networks[network]
    ai, rate = 2 * madds / nbytes, 2 * madds / (ns * 1e-9)
    roof = min(peak_fp32, bandwidth * ai)
    color = ponni_color if implementation == "PONNI" else pytorch_color
    ax.plot([ai], [rate / 1e12], linestyle="none", marker="o" if implementation == "PONNI" else "s", markersize=4.6,
            markerfacecolor=color if implementation == "PONNI" else "white", markeredgecolor=color, markeredgewidth=1.0, zorder=3)
    label = f"{network.split()[0]} ({100 * rate / roof:.0f}%)"
    if place == "leader": #no room beside the point, so the label sits in the empty band below it
        ax.annotate(label, xy=(ai, rate / 1e12), xytext=(12, 1.9), ha="left", va="center", fontsize=8, color=ink,
                    arrowprops=dict(arrowstyle="-", color=muted, linewidth=0.5, shrinkA=1, shrinkB=3))
    else:
        ax.text(ai * place[0], rate / 1e12 * place[1], label, ha=place[2], va=place[3], fontsize=8, color=ink)
    table.append(f"| {network} | {implementation} | {ai:.1f} | {ns:.4g} | {rate / 1e12:.3g} | {roof / 1e12:.3g} | {100 * rate / roof:.1f}% |")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.2, 600)
ax.set_ylim(0.05, 60)
ax.xaxis.set_major_locator(FixedLocator([1, 10, 100]))
ax.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_locator(LogLocator(base=10, subs=range(2, 10), numticks=12))
    axis.set_minor_formatter(NullFormatter())
ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
ax.set_ylabel("Performance (TFLOP/s)")
fig.canvas.draw() #do the constrained layout first, so the angle of the slope on the page is final
(x0, y0), (x1, y1) = ax.transData.transform([(0.4, bandwidth * 0.4 / 1e12), (4, bandwidth * 4 / 1e12)])
ax.text(0.5, bandwidth * 0.5 / 1e12 * 0.5, "HBM 1,935 GB/s", ha="left", va="top", fontsize=8, color=ink,
        rotation=np.degrees(np.arctan2(y1 - y0, x1 - x0)), rotation_mode="anchor")
fig.legend(handles=[Line2D([], [], linestyle="none", marker="o", markersize=4.6, markerfacecolor=ponni_color, markeredgecolor=ponni_color, label="PONNI infer_batch"),
                    Line2D([], [], linestyle="none", marker="s", markersize=4.6, markerfacecolor="white", markeredgecolor=pytorch_color, label="PyTorch eager")],
           loc="outside upper center", ncol=2)
fig.savefig(output / "roofline.pdf")
fig.savefig(output / "roofline.png", dpi=600)
plt.close(fig)

live = {} #automaton states that xor/build/cpu/automaton wrote as binary pgm files (live cells black)
for steps in (63, 64):
    data = (here / "data" / f"pattern_{steps}.pgm").read_bytes()
    fields, position = [], 0
    while len(fields) < 4: #magic, width, height, maxval, with whitespace between them
        while data[position:position + 1].isspace():
            position += 1
        end = position
        while not data[end:end + 1].isspace():
            end += 1
        fields.append(data[position:end])
        position = end
    width, height = int(fields[1]), int(fields[2])
    cells = np.frombuffer(data[position + 1:position + 1 + width * height], dtype=np.uint8).reshape(height, width)
    center = height // 2
    live[steps] = (cells < 128 if cells.mean() > 127 else cells >= 128)[center - 72:center + 73, center - 72:center + 73] #central 145 x 145 cells
fig, axes = plt.subplots(1, 2, figsize=(single, 1.85), layout="constrained")
for ax, steps, letter in zip(axes, (63, 64), "ab"):
    ax.imshow(live[steps], cmap="Greys", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"({letter}) {steps} steps", loc="left", fontsize=8, pad=2)
fig.savefig(output / "automaton_pattern.pdf")
fig.savefig(output / "automaton_pattern.png", dpi=600)
plt.close(fig)
image = np.kron(live[63].astype(np.uint8), np.ones((12, 12), dtype=np.uint8)) #a crisp copy for the title slide
plt.imsave(output / "title_pattern.png", np.where(image[..., None] > 0, np.array([0x1c, 0x5c, 0xab], np.uint8), np.array([255, 255, 255], np.uint8)))

(output / "roofline_points.md").write_text("\n".join([
    "# Roofline points (A100 80GB PCIe, FP32)", "",
    "Arithmetic intensity uses only the necessary bytes (FP32 inputs read and outputs written once per sample); "
    "FLOP = 2 per multiply-add, activations and biases not counted. Peak 19.5 TFLOP/s and 1,935 GB/s from the NVIDIA A100 datasheet.", "",
    "| network | implementation | FLOP/byte | fastest ns/sample | TFLOP/s | roof TFLOP/s | of roof |", "|---|---|---|---|---|---|---|"] + table) + "\n")
print("\n".join(table))
