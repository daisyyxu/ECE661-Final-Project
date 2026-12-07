"""Poster/report figures built from saved results; no training, no torch needed.

Usage (needs numpy and matplotlib): python make_figures.py
"""
import csv, json, zipfile
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent / "outputs"
OUT = REPO / "figures"
OUT.mkdir(parents=True, exist_ok=True)
SIZES = [3, 5, 7, 16]
CLASSES = "airplane automobile bird cat deer dog frog horse ship truck".split()
KINDS = [("optimized", "Optimized", "#1f4e9e", "o", "-"),
         ("noise", "Random noise", "#f2a33c", "s", "--"),
         ("real", "Real image", "#5bbfae", "^", ":")]
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 14, "axes.linewidth": 1.0, "axes.titlesize": 15,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "grid.linestyle": "--", "grid.linewidth": 0.6, "grid.color": "#bbbbbb", "axes.axisbelow": True,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1,
    "savefig.facecolor": "white", "pdf.fonttype": 42})

un = json.loads((REPO / "untargeted/results.json").read_text())["results"]
tg = json.loads((REPO / "targeted/results.json").read_text())["results"]
T = {(r["size"], r["target_class"], r["placement"], r["kind"]): r for r in tg}
assert len(T) == 240

def save(fig, name):
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    fig.savefig(OUT / name.replace(".png", ".pdf"), bbox_inches="tight"); plt.close(fig)

def table(name, header, rows):
    with open(OUT / name, "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    print(name); [print("  ", r) for r in [header] + rows]

# 1. ASR vs size
fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
x = range(4)
for kind, label, color, marker, line in KINDS:
    u = [100 * un[str(s)]["random"][kind]["asr"] for s in SIZES]
    t = [100 * np.mean([T[s, c, "random", kind]["asr"] for c in range(10)]) for s in SIZES]
    for ax, values in zip(axes, (u, t)):
        ax.plot(x, values, color=color, marker=marker, ls=line, lw=1.8, ms=7, mfc="white", mew=1.8, label=label)
        if kind == "optimized":
            for i, v in enumerate(values):
                ax.annotate(f"{v:.0f}%", (i, v), textcoords="offset points", xytext=(-4, 9), ha="right")
for ax, title in zip(axes, ("(a) Untargeted", "(b) Targeted (mean of 10 classes)")):
    ax.set_title(title); ax.set_xticks(list(x), [f"{s}×{s}" for s in SIZES])
    ax.set_xlabel("Patch size"); ax.set_ylim(0, 108); ax.set_xlim(-.45, 3.25); ax.grid(True)
axes[0].set_ylabel("Attack success rate (%)"); axes[0].legend(loc="upper left")
save(fig, "fig1_asr_vs_size.png")

# 2. Targeted ASR per class
M = np.array([[100 * T[s, c, "random", "optimized"]["asr"] for s in SIZES] for c in range(10)])
fig, ax = plt.subplots(figsize=(6, 6.4))
im = ax.imshow(M, cmap="Blues", vmin=0, vmax=100, aspect="auto")
fig.colorbar(im, ax=ax, label="ASR (%)", fraction=.05, pad=.03)
for (i, j), v in np.ndenumerate(M):
    ax.text(j, i, f"{v:.1f}", ha="center", va="center", color="white" if v > 55 else "black")
ax.set_xticks(range(4), [f"{s}×{s}" for s in SIZES]); ax.set_yticks(range(10), CLASSES)
ax.set_title("Targeted ASR (%) on ResNet18"); ax.tick_params(which="both", length=0); ax.set_xlabel("Patch size"); ax.set_ylabel("Target class")
ax.set_xticks(np.arange(-.5, 4), minor=True); ax.set_yticks(np.arange(-.5, 10), minor=True)
ax.grid(which="minor", color="white", ls="-", lw=1.2)
save(fig, "fig2_targeted_heatmap.png")
table("targeted_asr_table.csv", ["target"] + [f"{p}_{s}" for p in ("random", "fixed") for s in SIZES],
      [[n] + [round(100 * T[s, c, p, "optimized"]["asr"], 2) for p in ("random", "fixed") for s in SIZES]
       for c, n in enumerate(CLASSES)])

# 3. Patches
def load(path, size):
    with zipfile.ZipFile(path) as z:
        key = [n for n in z.namelist() if n.endswith("/data/0")]
        a = np.frombuffer(z.read(key[0]), dtype="<f4")
    assert a.size == 3 * size * size and a.min() >= 0 and a.max() <= 1, path
    return a.reshape(3, size, size).transpose(1, 2, 0)

fig, axes = plt.subplots(4, 11, figsize=(14, 5.6))
for i, s in enumerate(SIZES):
    paths = [REPO / f"untargeted/patch_{s}.pt"] + [REPO / f"targeted/patch_{n}_{s}.pt" for n in CLASSES]
    for j, (ax, p) in enumerate(zip(axes[i], paths)):
        ax.imshow(load(p, s), interpolation="nearest"); ax.set_xticks([]); ax.set_yticks([])
        for side in ax.spines.values(): side.set_linewidth(.8)
        if i == 0: ax.set_title((["untargeted"] + CLASSES)[j], fontsize=12)
    axes[i, 0].set_ylabel(f"{s}×{s}")
save(fig, "fig3_patches.png")

# 4. Transfer, 16x16
def rows(path): return list(csv.DictReader(open(REPO / path)))
tu = rows("transferability/transfer_asr.csv")
tt = rows("targeted_transferability/targeted_transfer_summary.csv")
models = ["ResNet18", "VGG16-BN", "DenseNet121"]
U, G = {}, {}
for kind, *_ in KINDS:
    U[kind] = [100 * un["16"]["random"][kind]["asr"]]
    G[kind] = [100 * np.mean([T[16, c, "random", kind]["asr"] for c in range(10)])]
    for m in models[1:]:
        key = lambda r, mk: r[mk] == m and r["Patch Size"] == "16" and r["Placement"] == "random" and r["Patch Type"] == kind
        U[kind].append(float(next(r for r in tu if key(r, "Model"))["ASR (%)"]))
        G[kind].append(float(next(r for r in tt if key(r, "Target Model"))["Macro Targeted ASR (%)"]))
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, data, title in zip(axes, (U, G), ("(a) Untargeted", "(b) Targeted (mean of 10 classes)")):
    for k, (kind, label, color, *_) in enumerate(KINDS):
        bars = ax.bar(np.arange(3) + (k - 1) * .27, data[kind], .25, color=color, linewidth=0, label=label)
        ax.bar_label(bars, fmt="%.0f", fontsize=11, padding=2)
    ax.set_title(title); ax.set_xticks(range(3), ["ResNet18\n(source)"] + models[1:]); ax.set_ylim(0, 112); ax.yaxis.grid(True); ax.tick_params(axis="x", length=0)
axes[0].set_ylabel("ASR (%), 16×16 patch"); axes[1].legend()
save(fig, "fig4_transfer_16.png")

# 5. Same metric (any misclassification) for both patch types
table("targeted_vs_untargeted.csv", ["size", "untargeted_patch", "targeted_patch_mean"],
      [[s, round(100 * un[str(s)]["random"]["optimized"]["asr"], 2),
        round(100 * np.mean([T[s, c, "random", "optimized"]["untargeted_asr"] for c in range(10)]), 2)] for s in SIZES])
