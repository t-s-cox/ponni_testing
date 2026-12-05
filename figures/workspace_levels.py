import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle

here = Path(__file__).resolve().parent
levels_dir = here.parent / "studies" / "generated" / "levels" #written by studies/compile_levels.py
double = 7.16 #ieee double-column width in inches
ink, muted, line = "#0b0b0b", "#52514e", "#9a9993"
style = { #action -> (edge, fill, line style, hatch); line style and hatch keep the actions apart in grayscale
    "stored": ("#2a78d6", "#dce9f9", "-", ""),
    "streamed": ("#eb6834", "#ffffff", "--", ""),
    "recomputed": ("#1baf7a", "#ffffff", "-", "////"),
    "boundary": (muted, "#ffffff", "-", ""),
}
labels = {"stored": "Stored in the per-sample workspace", "streamed": "Streamed into the next layer",
          "recomputed": "Calculated again for each layer that uses it", "boundary": "Input or output"}
positions = { #node id in the compiled graph -> (x, y); top: 3-layer chain, middle: 2 branches, bottom: 3 branches
    0: (18, 76), 1: (32, 76), 2: (46, 76),
    3: (18, 54), 4: (32, 60), 5: (32, 48),
    6: (18, 21), 7: (32, 33), 8: (32, 21), 9: (32, 9),
    10: (60, 43), 11: (74, 43), 12: (88, 43),
    "input": (4, 43),
}
box_w, box_h = 8, 9
kind = {"materialize": "stored", "retain": "stored", "stream": "streamed", "recompute": "recomputed"}
plt.rcParams.update({"font.family": "Nimbus Sans", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 8, "pdf.fonttype": 42,
                     "ps.fonttype": 42, "axes.linewidth": 0.6, "hatch.linewidth": 0.5, "legend.frameon": False, "savefig.dpi": 600})

levels = []
for level in range(1, 6):
    out = levels_dir / f"L{level}"
    header = (out / f"WorkspaceLevelsL{level}.hpp").read_text()
    levels.append({"level": level, "ir": json.loads((out / "canonical_ir.json").read_text()),
                   "schedule": json.loads((out / "optimization_report.json").read_text())["dense_chain_schedule"],
                   "peak": int(header.split("sample_local_workspace_elements = ")[1].split(";")[0])})

fig, axes = plt.subplots(2, 3, figsize=(double, 3.55), layout="constrained")
for ax, level, letter in zip(axes.flat, levels, "abcde"):
    ax.set_xlim(-1, 93)
    ax.set_ylim(2, 82)
    ax.axis("off")
    ax.set_title(f"({letter}) Level {level['level']}", loc="left", pad=2)
    ir = level["ir"]
    decided = {d["producer_id"]: (kind[d["action"]], d) for d in level["schedule"]["decisions"]}
    nodes = {n["id"]: n for n in ir["nodes"]}
    producer_of = {t: n["id"] for n in ir["nodes"] for t in n["outputs"]}
    for node_id, node in nodes.items(): #connectors from the right edge of a box to the left edge of the next
        for tensor in node["inputs"]:
            info = ir["tensors"][str(tensor)]
            if info["is_constant"]:
                continue
            start, end = positions["input" if info["is_input"] else producer_of[tensor]], positions[node_id]
            action = decided.get(producer_of.get(tensor), ("boundary", None))[0]
            color, width = (style[action][0], 1.3) if action in ("streamed", "recomputed") else (line, 0.5)
            ax.plot([start[0] + box_w / 2, end[0] - box_w / 2], [start[1], end[1]], color=color, linewidth=width,
                    linestyle=style[action][2] if action == "streamed" else "-", zorder=1, solid_capstyle="butt")
    boxes = [("input", "12", "boundary", None)] + [
        (node_id, "+" if node["op"] == "PointwiseRegion" else
         str(next(d for d in ir["tensors"][str(node["outputs"][0])]["shape"] if d != "batch")), *decided.get(node_id, ("boundary", None)))
        for node_id, node in nodes.items()]
    for node_id, label, action, decision in boxes: #each box is a layer labeled with its output width
        (x, y), (edge, fill, line_style, hatch) = positions[node_id], style[action]
        ax.add_patch(Rectangle((x - box_w / 2, y - box_h / 2), box_w, box_h, facecolor=fill, edgecolor=edge, linestyle=line_style,
                               hatch=hatch, linewidth=0.9, zorder=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=8, color=ink, zorder=5,
                bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none") if hatch else None)
        if action == "recomputed":
            ax.text(x, y - box_h / 2 - 1, f"×{len(decision['consumer_ids'])}", ha="center", va="top", fontsize=8, color=ink)

table = axes.flat[5]
table.set_xlim(0, 100)
table.set_ylim(0, 100)
table.axis("off")
table.set_title("(f) Storage and extra multiply-adds", loc="left", pad=2)
rows = [("Level", "Floats\nstored", "Extra\nmultiply-adds")] + [
    (str(level["level"]) + (" (default)" if level["level"] == 3 else ""), str(level["peak"]), f"+{level['schedule']['recompute_extra_madds']}")
    for level in levels]
for i, row in enumerate(rows):
    for x, text, align in zip((6, 50, 96), row, ("left", "right", "right")):
        table.text(x, 84 if i == 0 else 66 - 12 * (i - 1), text, ha=align, va="center", fontsize=8, color=muted if i == 0 else ink, linespacing=1.1)
table.plot([6, 96], [74, 74], color=ink, linewidth=0.5)
table.text(6, 2, f"Level 1: {levels[0]['schedule'].get('total_madds', 2090):,} multiply-adds per sample", fontsize=8, color=muted, va="bottom")
handles = [Patch(facecolor=style[k][1], edgecolor=style[k][0], linestyle=style[k][2], hatch=style[k][3], linewidth=0.9, label=labels[k])
           for k in ("stored", "streamed", "recomputed", "boundary")]
fig.legend(handles=handles, loc="outside upper center", ncol=2, handlelength=1.6, columnspacing=2.0)
fig.savefig(here / "output" / "workspace_levels.pdf")
fig.savefig(here / "output" / "workspace_levels.png", dpi=600)
