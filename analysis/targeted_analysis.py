
import argparse
from pathlib import Path
import math
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "outputs" / "targeted"
OUT_DIR = RESULTS_DIR / "analysis"

SIZES = [3, 5, 7, 16]
KINDS = ["optimized", "noise", "real"]
COLORS = {"optimized": "#264D73", "noise": "#BC7633", "real": "#7D8790"}

sns.set_theme(style="whitegrid", context="notebook")


def save_figure(fig, filename):
    fig.savefig(OUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_results():
    path = RESULTS_DIR / "asr_summary.csv"
    df = pd.read_csv(path)
    required = {
        "size", "target_class", "target_name", "placement", "kind",
        "asr", "conditional_asr", "untargeted_asr",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{path.name} is missing columns: {sorted(missing)}")

    keys = ["size", "target_class", "placement", "kind"]
    if df.duplicated(keys).any():
        raise ValueError("Select one ResNet18 run before comparing conditions.")

    targets = (
        df[["target_class", "target_name"]]
        .drop_duplicates()
        .sort_values("target_class")["target_name"]
        .tolist()
    )
    if len(targets) != 10:
        warnings.warn(f"Found {len(targets)} target classes. Check run coverage.")

    counts = (
        df.groupby(["size", "placement", "kind"])["target_class"]
        .nunique()
        .rename("n_targets")
    )
    counts.to_csv(OUT_DIR / "coverage.csv")
    return df, targets


def plot_heatmaps(df, targets):
    fig, axes = plt.subplots(
        1, 2, figsize=(10, 6), sharey=True, layout="constrained"
    )
    for ax, placement in zip(axes, ["random", "fixed"]):
        rows = df.query("kind == 'optimized' and placement == @placement")
        grid = rows.pivot(index="target_name", columns="size", values="asr")
        grid = grid.reindex(index=targets, columns=SIZES) * 100
        sns.heatmap(
            grid, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
            cbar=ax is axes[-1], cbar_kws={"label": "Targeted ASR (%)"},
            linewidths=0.5, ax=ax,
        )
        ax.set(title=f"{placement.title()} placement at evaluation",
               xlabel="Patch side length (pixels)", ylabel="")
    axes[0].set_ylabel("Target class")
    save_figure(fig, "01_targeted_heatmaps.png")


def plot_baselines(df):
    rows = df.query("placement == 'random'")
    wide = rows.pivot(
        index=["size", "target_class", "target_name"], columns="kind", values="asr"
    ).reindex(columns=KINDS)

    # Compare each patch type on the same target classes within a size.
    matched = wide.dropna().mul(100)
    summary = matched.groupby(level="size").agg(["mean", "count"])
    summary.to_csv(OUT_DIR / "baseline_summary.csv")

    means = matched.groupby(level="size").mean()
    counts = matched.groupby(level="size").size()
    complete = means.loc[counts[counts == 10].index].reindex(SIZES).dropna()
    if complete.empty:
        warnings.warn("No size has all 10 matched targets for the baseline plot.")
        return

    ax = complete.plot.bar(
        figsize=(8, 4.6), color=[COLORS[kind] for kind in KINDS], rot=0
    )
    ax.set(xlabel="Patch side length (pixels)", ylabel="Mean targeted ASR (%)",
           title="Optimized patches and baselines under random placement",
           ylim=(0, 105))
    ax.legend(title="Patch type")
    save_figure(ax.figure, "02_baseline_comparison.png")


def plot_targeted_vs_untargeted(df):
    rows = df.query("kind == 'optimized' and placement == 'random'").copy()
    columns = ["conditional_asr", "untargeted_asr"]
    rows.to_csv(OUT_DIR / "targeted_patch_outcomes_by_class.csv", index=False)

    complete = rows.dropna(subset=columns)
    counts = complete.groupby("size")["target_class"].nunique()
    means = complete.groupby("size")[columns].mean().mul(100)
    means = means.loc[counts[counts == 10].index].reindex(SIZES).dropna()
    if means.empty:
        warnings.warn("No size has all 10 targets for the outcome comparison.")
        return

    means.columns = ["Predicts the specified target", "Predicts any wrong label"]
    means.to_csv(OUT_DIR / "targeted_patch_outcomes_mean_pct.csv")
    ax = means.plot.bar(figsize=(8, 4.6), color=["#264D73", "#BC7633"], rot=0)
    ax.set(xlabel="Patch side length (pixels)", ylabel="Mean success rate (%)",
           title="Two outcomes for the same targeted patches", ylim=(0, 105))
    ax.legend()
    save_figure(ax.figure, "03_targeted_patch_outcomes.png")


def analyze_patch_patterns(df, targets):
    rows = df.query("kind == 'optimized' and placement == 'random'")
    scores = rows.set_index(["target_name", "size"])["asr"]
    fig, axes = plt.subplots(
        len(SIZES), len(targets),
        figsize=(max(8, 1.25 * len(targets)), 5.5),
        squeeze=False, layout="constrained",
    )
    stats = []

    for row, size in enumerate(SIZES):
        for col, target in enumerate(targets):
            ax = axes[row, col]
            ax.set_xticks([])
            ax.set_yticks([])
            if row == 0:
                ax.set_title(target, fontsize=9)
            if col == 0:
                ax.set_ylabel(f"{size}×{size}", fontsize=9)

            path = RESULTS_DIR / f"patch_{target}_{size}.pt"
            if not path.exists():
                ax.text(0.5, 0.5, "Missing", ha="center", va="center",
                        transform=ax.transAxes, fontsize=8)
                continue

            patch = torch.load(path, map_location="cpu", weights_only=True)
            patch = patch.detach().float().reshape(3, size, size)
            ax.imshow(patch.permute(1, 2, 0).clamp(0, 1), interpolation="nearest")
            asr = scores.get((target, size), math.nan)
            if math.isfinite(asr):
                ax.set_xlabel(f"{asr:.1%}", fontsize=8)

            horizontal = (patch[:, :, 1:] - patch[:, :, :-1]).abs().mean()
            vertical = (patch[:, 1:, :] - patch[:, :-1, :]).abs().mean()
            stats.append({
                "target": target,
                "size": size,
                "targeted_asr_pct": 100 * asr,
                "mean_neighbor_difference": ((horizontal + vertical) / 2).item(),
                "fraction_near_pixel_bounds": (
                    ((patch <= 0.05) | (patch >= 0.95)).float().mean().item()
                ),
            })

    fig.suptitle("Learned patch patterns and random-placement targeted ASR")
    save_figure(fig, "04_learned_patch_patterns.png")

    if not stats:
        warnings.warn("No saved patch tensors found.")
        return

    patterns = pd.DataFrame(stats)
    patterns.to_csv(OUT_DIR / "patch_pattern_metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sns.scatterplot(
        data=patterns, x="mean_neighbor_difference", y="targeted_asr_pct",
        hue="size", style="size", palette="deep", s=70, ax=ax,
    )
    ax.set(xlabel="Mean absolute difference between neighboring pixels",
           ylabel="Targeted ASR (%)", title="Patch texture and success by size")
    save_figure(fig, "05_patch_texture_vs_asr.png")


def main():
    global RESULTS_DIR, OUT_DIR
    parser = argparse.ArgumentParser(description="Analyze saved targeted patch results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    RESULTS_DIR = args.results_dir
    OUT_DIR = args.out_dir or RESULTS_DIR / "analysis"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, targets = load_results()
    plot_heatmaps(df, targets)
    plot_baselines(df)
    plot_targeted_vs_untargeted(df)
    analyze_patch_patterns(df, targets)
    print(f"Saved analysis to {OUT_DIR}")


if __name__ == "__main__":
    main()