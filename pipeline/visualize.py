"""One chart function per analytical question.

Each function takes the result of the matching function in analyze.py and returns
a matplotlib Figure. save() writes a figure to the outputs folder.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

BLUE, GRAY, INK = "#257de0", "#666666", "#191919"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1b64be", "#efefef", "#e76624"])

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#bbbbbb",
    "axes.labelcolor": GRAY,
    "xtick.color": GRAY,
    "ytick.color": GRAY,
    "axes.grid": True,
    "grid.color": "#eeeeee",
    "axes.axisbelow": True,
    "axes.titleweight": "bold",
    "axes.titlesize": 12,
    "axes.titlelocation": "left",
}
plt.rcParams.update(STYLE)


def save(fig: plt.Figure, name: str, out_dir: Path = OUTPUT_DIR) -> Path:
    """Save a figure as PNG in out_dir and close it."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def _suptitle(fig, text):
    fig.suptitle(text, x=0.01, ha="left", fontweight="bold")


def _rate_bars_h(ax, table, base_rate, title):
    """Horizontal bars of subscription rate; the first row of the table goes on top."""
    table = table.iloc[::-1]
    ax.barh(table.index.astype(str), table["rate"], color=BLUE, height=0.65)
    ax.axvline(base_rate, color=GRAY, ls="--", lw=1)
    for i, (rate, n) in enumerate(zip(table["rate"], table["contacts"])):
        ax.text(rate + 0.01, i, f"{rate:.0%}  n={n:,}", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, max(table["rate"].max() * 1.45, 0.2))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(title)
    ax.grid(axis="y", visible=False)


def _rate_bars_v(ax, table, base_rate, title):
    """Vertical bars of subscription rate with the value on top."""
    ax.bar(table.index.astype(str), table["rate"], color=BLUE, width=0.65)
    ax.axhline(base_rate, color=GRAY, ls="--", lw=1)
    for i, rate in enumerate(table["rate"]):
        ax.text(i, rate + table["rate"].max() * 0.02, f"{rate:.0%}",
                ha="center", fontsize=9, color=INK)
    ax.set_ylim(0, table["rate"].max() * 1.15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_title(title)
    ax.grid(axis="x", visible=False)


def plot_target_balance(balance: dict) -> plt.Figure:
    """Q2. Contacts that did and did not subscribe."""
    counts = balance["counts"].loc[["no", "yes"]]
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.barh(counts.index, counts.values, color=[GRAY, BLUE], height=0.6)
    for i, v in enumerate(counts.values):
        ax.text(v + counts.max() * 0.01, i, f"{v:,}  ({v / counts.sum():.1%})",
                va="center", color=INK)
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_title("Did the client subscribe to a term deposit?")
    ax.set_xlabel("Contacts")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    return fig


def plot_numeric_distributions(distributions: dict) -> plt.Figure:
    """Q3. Histogram of every numeric feature."""
    histograms = distributions["histograms"]
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.5))
    for ax, (col, (counts, edges)) in zip(axes.flat, histograms.items()):
        ax.stairs(counts, edges, fill=True, color=BLUE)
        ax.set_title(col)
        ax.grid(axis="x", visible=False)
    _suptitle(fig, "Distribution of numeric features")
    fig.tight_layout()
    return fig


def plot_rate_by_category(tables: dict, base_rate: float, title: str, ncols: int = 3) -> plt.Figure:
    """Q4. Subscription rate per category, one panel per feature."""
    nrows = int(np.ceil(len(tables) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.2 * nrows), squeeze=False)
    for ax, (col, table) in zip(axes.flat, tables.items()):
        _rate_bars_h(ax, table, base_rate, col)
    for ax in axes.flat[len(tables):]:
        ax.set_visible(False)
    _suptitle(fig, f"{title} (dashed line = overall {base_rate:.1%})")
    fig.tight_layout()
    return fig


def plot_rate_by_numeric(tables: dict, base_rate: float) -> plt.Figure:
    """Q5. Subscription rate by age group, number of calls and previous contact."""
    titles = {"age_group": "Age group",
              "campaign": "Calls in this campaign (campaign)",
              "previous_contact": "Previous contact (pdays != 999)"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (key, title) in zip(axes, titles.items()):
        _rate_bars_v(ax, tables[key], base_rate, title)
    _suptitle(fig, f"Subscription rate by numeric feature (dashed line = overall {base_rate:.1%})")
    fig.tight_layout()
    return fig


def plot_correlations(corr: dict) -> plt.Figure:
    """Q6. Correlation between numeric features and the target (lower triangle)."""
    matrix = corr["matrix"]
    fig, ax = plt.subplots(figsize=(9, 7.5))
    sns.heatmap(matrix, mask=np.triu(np.ones_like(matrix, dtype=bool)), cmap=DIVERGING,
                vmin=-1, vmax=1, annot=True, fmt=".2f", annot_kws={"size": 8},
                linewidths=1, linecolor="white",
                cbar_kws={"shrink": 0.7, "label": "Pearson r"}, ax=ax)
    ax.set_title("Correlation between numeric features and the target")
    ax.grid(False)
    fig.tight_layout()
    return fig


def plot_duration_leakage(leak: dict) -> plt.Figure:
    """Q7. Call duration for clients who did and did not subscribe."""
    fig, ax = plt.subplots(figsize=(8, 3))
    for label, color in [("no", GRAY), ("yes", BLUE)]:
        ax.stairs(leak["histograms"][label], leak["edges"], fill=True, alpha=0.6,
                  color=color, label=f"y = {label}")
    ax.legend(frameon=False)
    ax.set_xlabel(f"Call duration in seconds (capped at {leak['edges'][-1]:,.0f})")
    ax.set_ylabel("Density")
    ax.set_title("duration separates the classes because it is measured after the outcome")
    fig.tight_layout()
    return fig


def plot_drift_over_time(drift: dict, base_rate: float) -> plt.Figure:
    """Q8. Subscription rate and Euribor rate across blocks of contacts in date order."""
    blocks = drift["blocks"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 3.8))
    _rate_bars_v(axes[0], blocks, base_rate, "Subscription rate over time")
    axes[1].plot(blocks.index.astype(str), blocks["euribor3m"], color=BLUE, lw=2, marker="o", ms=6)
    axes[1].set_ylabel("%")
    axes[1].set_title("3-month Euribor rate over time (euribor3m)")
    for ax in axes:
        ax.set_xlabel("Block of contacts, oldest (1) to newest (10)")
    fig.tight_layout()
    return fig


# --- Modeling ---

# Fixed color per model (never reassigned): the neural network, the paper's best model, gets slot 1.
MODEL_COLORS = {"NN": "#257de0", "LR": "#f47230", "DT": "#00b894", "SVM": "#f2a600",
                "NN+": "#ee7fac"}


def plot_holdout_results(runs: pd.DataFrame, n_rows: int) -> plt.Figure:
    """Modeling phase: AUC and ALIFT of every run, with the mean marked."""
    models = list(dict.fromkeys(runs["model"]))
    n_runs = runs["run"].nunique()
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, metric, label in [(axes[0], "auc", "AUC"), (axes[1], "alift", "ALIFT")]:
        for i, name in enumerate(models):
            values = runs.loc[runs["model"] == name, metric].to_numpy()
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, s=36,
                       color=MODEL_COLORS[name], alpha=0.75, edgecolor="white", linewidth=1)
            mean = values.mean()
            ax.hlines(mean, i - 0.28, i + 0.28, color=INK, lw=2)
            ax.text(i + 0.32, mean, f"{mean:.3f}", va="center", fontsize=9, color=INK)
        ax.set_xticks(range(len(models)), models)
        ax.set_xlim(-0.5, len(models) - 0.3)
        ax.set_title(label)
        ax.grid(axis="x", visible=False)
    _suptitle(fig, f"Modeling phase: {n_runs} random 2/3 train, 1/3 validation runs "
                   f"on {n_rows:,} contacts from 2008-2009 (line = mean)")
    fig.tight_layout()
    return fig


def plot_rolling_curves(predictions: pd.DataFrame, summary: pd.DataFrame) -> plt.Figure:
    """Rolling window phase: ROC curves and cumulative lift curves on the test year."""
    from sklearn.metrics import roc_curve

    from pipeline.evaluate import lift_curve

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for name in summary.index:
        g = predictions[predictions["model"] == name]
        fpr, tpr, _ = roc_curve(g["y"], g["score"])
        called, reached = lift_curve(g["y"], g["score"])
        color = MODEL_COLORS[name]
        axes[0].plot(fpr, tpr, color=color, lw=2, label=f"{name}  AUC {summary.loc[name, 'auc']:.3f}")
        axes[1].plot(called, reached, color=color, lw=2,
                     label=f"{name}  ALIFT {summary.loc[name, 'alift']:.3f}")
    for ax in axes:
        ax.plot([0, 1], [0, 1], color=GRAY, ls="--", lw=1, label="Random")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.01)
        ax.set_aspect("equal")
        ax.legend(frameon=False, loc="lower right")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (subscribers found)")
    axes[0].set_title("ROC curve")
    axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[1].set(xlabel="Contacts called, best scores first",
                ylabel="Subscribers reached")
    axes[1].set_title("Cumulative lift curve")
    n_test = predictions["row"].nunique()
    _suptitle(fig, f"Rolling window phase: {n_test:,} contacts from 2010, "
                   "each predicted by a model trained on the previous contacts")
    fig.tight_layout()
    return fig


def plot_nn_plus_choices(counts: dict) -> plt.Figure:
    """Contribution: how often NN+ tuning picked each feature set, architecture and weight decay."""
    titles = {"features": "Feature set", "layers": "Hidden layers", "alpha": "L2 weight decay (alpha)"}
    fig, axes = plt.subplots(1, len(counts), figsize=(5 * len(counts), 3.2))
    for ax, (key, values) in zip(np.atleast_1d(axes), counts.items()):
        values = values.sort_values()
        ax.barh(values.index, values.values, color=MODEL_COLORS["NN+"], height=0.6)
        for i, v in enumerate(values.values):
            ax.text(v + 0.2, i, str(v), va="center", fontsize=9, color=INK)
        ax.set_xlim(0, values.sum())
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.set_xlabel("Runs")
        ax.set_title(titles.get(key, key))
        ax.grid(axis="y", visible=False)
    _suptitle(fig, "NN+ tuning: what the internal holdout chose in each run")
    fig.tight_layout()
    return fig


# Moro, Cortez & Rita (2014): Table 3 (modeling phase) and Table 5 (rolling window), AUC.
PAPER_AUC = pd.DataFrame({"validation": [0.900, 0.833, 0.891, 0.929],
                          "rolling": [0.715, 0.757, 0.767, 0.794]},
                         index=["LR", "DT", "SVM", "NN"])
PAPER_GRAY = "#7a7a7a"


def plot_vs_paper(holdout_summary: pd.DataFrame, rolling_summary: pd.DataFrame,
                  paper: pd.DataFrame = PAPER_AUC) -> plt.Figure:
    """AUC of each model, this project against the paper, in both phases (dumbbell chart)."""
    panels = [("validation", holdout_summary["auc_mean"], "Modeling phase: 20 validation runs"),
              ("rolling", rolling_summary["auc"], "Rolling window: most recent year")]
    models = list(holdout_summary.index)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, (phase, ours, title) in zip(axes, panels):
        ax.text(1.06, -0.75, "gap", ha="right", va="bottom", fontsize=9, color=GRAY, fontweight="bold")
        for i, name in enumerate(models):
            mine = ours[name]
            # Value labels go on the outer side of each dot, so the pair never collides.
            mine_left = name not in paper.index or mine <= paper.loc[name, phase]
            if name in paper.index:
                theirs = paper.loc[name, phase]
                ax.plot([mine, theirs], [i, i], color="#d0d0d0", lw=2, zorder=1, solid_capstyle="round")
                ax.scatter(theirs, i, s=90, facecolor="white", edgecolor=PAPER_GRAY, lw=2, zorder=3)
                ax.text(theirs + (0.008 if mine_left else -0.008), i, f"{theirs:.3f}", va="center",
                        ha="left" if mine_left else "right", fontsize=9, color=GRAY)
                ax.text(1.06, i, f"{mine - theirs:+.3f}", ha="right", va="center", fontsize=9, color=INK)
            else:
                ax.text(1.06, i, "ours only", ha="right", va="center", fontsize=8.5, color=GRAY)
            ax.scatter(mine, i, s=90, color=MODEL_COLORS["NN"], edgecolor="white", lw=1.5, zorder=4)
            ax.text(mine + (-0.008 if mine_left else 0.008), i, f"{mine:.3f}", va="center",
                    ha="right" if mine_left else "left", fontsize=9, color=INK)
        ax.set_xlim(0.5, 1.06)
        ax.set_xticks(np.arange(0.5, 1.01, 0.1))
        ax.set_ylim(len(models) - 0.4, -0.9)
        ax.set_yticks(range(len(models)), models)
        ax.set_xlabel("ROC-AUC (0.5 = random ranking, 1 = perfect)")
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
    for label in axes[0].get_yticklabels():
        if label.get_text() == "NN":
            label.set_fontweight("bold")
            label.set_color(INK)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=9, mfc="white", mec=PAPER_GRAY, mew=2,
                          label="Paper (Moro et al., 2014)"),
               plt.Line2D([], [], ls="", marker="o", ms=9, color=MODEL_COLORS["NN"],
                          label="This project")]
    fig.legend(handles=handles, loc="upper right", ncol=2, frameon=False, fontsize=10)
    _suptitle(fig, "This project vs the paper: same models and method, AUC on the public data")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig
