from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle

output = Path(__file__).resolve().parent / "output"
double = 7.16 #ieee double-column width in inches
ink, muted, line = "#0b0b0b", "#52514e", "#9a9993"
stored, stored_fill, streamed = "#2a78d6", "#dce9f9", "#eb6834" #the same encoding as workspace_levels.py
panel_w, panel_h = 3.4, 2.25 #inches; panel units are 100 wide, so circles stay round
plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})


def node(ax, x, y, label):
    ax.add_patch(Circle((x, y), 3.4, facecolor="white", edgecolor=muted, linewidth=0.8, zorder=3))
    ax.text(x, y, label, ha="center", va="center", fontsize=8, color=ink, zorder=4)


def box(ax, x, y, w, h, label="", edge=muted, face="white", style="-", fontsize=8):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linestyle=style, linewidth=0.8, zorder=2))
    if label:
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=fontsize, color=ink, zorder=4)


def link(ax, start, end, color=line, width=0.5, style="-", head=False):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>" if head else "-", mutation_scale=7, color=color,
                                 linewidth=width, linestyle=style, zorder=1, shrinkA=0, shrinkB=0))


fig = plt.figure(figsize=(double, panel_h + 0.1))
inputs = [(8, 46 - 8 * i) for i in range(4)]
for k, title in enumerate(["(a) Level 1: store", "(b) Levels 2–5: stream (same generated code)"]):
    ax = fig.add_axes((0.01 + 0.5 * k, 0.0, panel_w / double, panel_h / (panel_h + 0.1)))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100 * panel_h / panel_w)
    ax.axis("off")
    ax.text(0, 100 * panel_h / panel_w, title, ha="left", va="top", fontsize=8, color=ink)
    if k == 0: #level 1: all 8 hidden values go into a per-sample array, then the output reads them back
        hidden = [(46, 51.5 - 5.5 * i) for i in range(8)]
        out = (84, 32)
        for xi in inputs:
            for hj in hidden:
                link(ax, (xi[0] + 3.4, xi[1]), (hj[0] - 3.6, hj[1]))
        for hj in hidden:
            link(ax, (hj[0] + 3.6, hj[1]), (out[0] - 3.4, out[1]), color=stored, width=0.6)
        box(ax, 40.5, 10.5, 11, 45, edge=stored)
        for j, hj in enumerate(hidden):
            box(ax, hj[0] - 3.6, hj[1] - 2.3, 7.2, 4.6, f"h{j}", edge=stored, face=stored_fill, fontsize=7.5)
        for j, xi in enumerate(inputs):
            node(ax, *xi, f"x{j}")
        node(ax, *out, "y")
        ax.text(46, 57, "workspace[8]: 8 floats per sample", ha="center", va="bottom", fontsize=8, color=ink)
        ax.text(46, 8.5, "1. calculate and store h0…h7", ha="center", va="top", fontsize=8, color=muted)
        ax.text(84, 26, "2. read all 8 values\nto calculate y", ha="center", va="top", fontsize=8, color=muted)
    else: #levels 2-5: each hidden value goes into the output sum as soon as it exists
        hidden, out = (44, 34), (80, 34)
        for xi in inputs:
            link(ax, (xi[0] + 3.4, xi[1]), (hidden[0] - 4, hidden[1]))
        box(ax, hidden[0] - 4, hidden[1] - 3, 8, 6, "h", edge=streamed, style="--")
        link(ax, (hidden[0] + 4, hidden[1]), (out[0] - 8, out[1]), color=streamed, width=0.9, style="--", head=True)
        box(ax, out[0] - 8, out[1] - 3.5, 16, 7, "y += w·h", edge=muted)
        ax.add_patch(FancyArrowPatch((out[0], out[1] - 3.5), (hidden[0], hidden[1] - 3), connectionstyle="arc3,rad=-0.5",
                                     arrowstyle="-|>", mutation_scale=7, color=ink, linewidth=0.6, zorder=1))
        for j, xi in enumerate(inputs):
            node(ax, *xi, f"x{j}")
        ax.text((hidden[0] + out[0]) / 2, 18, "repeat for h0…h7", ha="center", va="center", fontsize=8, color=ink)
        ax.text(hidden[0], 41, "one hidden value at a time", ha="center", va="bottom", fontsize=8, color=ink)
        ax.text(46, 8.5, "0 floats stored between the layers", ha="center", va="top", fontsize=8, color=muted)
fig.savefig(output / "workspace_xor.pdf")
fig.savefig(output / "workspace_xor.png", dpi=600)
