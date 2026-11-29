from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ============================================================
# LARGE MANUSCRIPT-QUALITY PLOT SETTINGS
# ============================================================
mpl.rcParams.update({
    "font.size": 60,
    "axes.titlesize": 60,
    "axes.labelsize": 60,
    "xtick.labelsize": 52,
    "ytick.labelsize": 52,
    "legend.fontsize": 50,
    "legend.title_fontsize": 50,
    "lines.linewidth": 5.0,
    "lines.markersize": 12,
    "axes.linewidth": 3.0,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

try:
    from scipy.interpolate import PchipInterpolator
except Exception:
    PchipInterpolator = None


MAIN_METRICS = [
    ("accuracy", "Accuracy"),
    ("macro_f1", "Macro-F1"),
    ("macro_precision", "Macro Precision"),
    ("macro_recall", "Macro Recall"),
    ("sensitivity", "Sensitivity"),
    ("specificity", "Specificity"),
    ("fnr", "False Negative Rate (FNR)"),
    ("fpr", "False Positive Rate (FPR)"),
    ("auroc", "AUROC"),
    ("auprc", "AUPRC"),
    ("mcc", "MCC"),
    ("loss", "Cross-Entropy Loss"),
]

COMMUNICATION_METRICS = [
    ("comm_total_mb", "Communication Cost per Round (MB)"),
    ("comm_cumulative_mb", "Cumulative Communication Cost (MB)"),
    ("uplink_latency_s", "Client-to-Cloud Latency (s)"),
    ("downlink_latency_s", "Cloud-to-Client Latency (s)"),
    ("round_trip_latency_s", "Round-Trip Communication Latency (s)"),
    ("local_training_seconds", "Local Training Time (s)"),
    ("aggregation_seconds", "Aggregation Time (s)"),
    ("evaluation_seconds", "Evaluation Time (s)"),
    ("round_seconds", "Total Round Time (s)"),
]


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.grid(
        alpha=0.22,
        linestyle="--",
        linewidth=1.5
    )

    ax.tick_params(
        axis="both",
        which="major",
        labelsize=52,
        width=3.0,
        length=10
    )


def round_ticks(max_round):
    if max_round <= 10:
        return list(range(1, max_round + 1))

    if max_round <= 20:
        return [1, 5, 10, 15, 20]

    desired = [1, 5, 10, 20, 30, 40, 50]
    return [x for x in desired if x <= max_round]


def smooth_xy(x, y, num=400):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if (
        len(x) < 3
        or PchipInterpolator is None
        or len(np.unique(x)) != len(x)
    ):
        return x, y

    xnew = np.linspace(
        x.min(),
        x.max(),
        num=num
    )

    return xnew, PchipInterpolator(x, y)(xnew)


def legend_top(ax, n_items, fontsize=50):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=min(3, max(1, n_items)),
        frameon=False,
        fontsize=fontsize,
        columnspacing=1.0,
        handlelength=2.0,
        handletextpad=0.5,
        labelspacing=0.35,
        borderaxespad=0.1,
    )


def draw_curve(
    ax,
    x,
    y,
    label,
    fill=False
):
    sx, sy = smooth_xy(x, y)

    if len(sx) == 0:
        return

    (line,) = ax.plot(
        sx,
        sy,
        linewidth=5.0,
        label=label
    )

    ax.plot(
        x,
        y,
        linestyle="None",
        marker="o",
        markersize=12,
        color=line.get_color()
    )

    finite = np.isfinite(sy)

    if fill and finite.any():
        ymin = np.nanmin(sy)

        baseline = (
            0.0
            if ymin >= 0
            else ymin - 0.03 * max(abs(ymin), 1e-9)
        )

        ax.fill_between(
            sx[finite],
            baseline,
            sy[finite],
            color=line.get_color(),
            alpha=0.05
        )


def save_fig(fig, out, stem):
    out = Path(out)
    out.mkdir(
        parents=True,
        exist_ok=True
    )

    fig.savefig(
        out / f"{stem}.pdf",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05
    )

    fig.savefig(
        out / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05
    )

    plt.close(fig)


def _multi_method_round_plot(
    df,
    specs,
    outdir
):
    methods = list(
        df["method"]
        .dropna()
        .unique()
    )

    max_round = int(
        df["round"].max()
    )

    ticks = round_ticks(
        max_round
    )

    for col, ylabel in specs:

        if col not in df.columns:
            continue

        # Large width and proportional height
        fig, ax = plt.subplots(
            figsize=(24, 16)
        )

        for method in methods:

            g = df[
                (df["method"] == method)
                & (df["round"] > 0)
            ].sort_values("round")

            draw_curve(
                ax,
                g["round"].to_numpy(),
                g[col].to_numpy(),
                method
            )

        ax.set_xlabel(
            "Round",
            fontsize=60
        )

        ax.set_ylabel(
            ylabel,
            fontsize=60
        )

        ax.set_xlim(
            1,
            max_round
        )

        ax.set_xticks(
            ticks
        )

        clean_axes(ax)

        legend_top(
            ax,
            len(methods),
            fontsize=50
        )

        # More vertical space for the 3-row legend
        fig.subplots_adjust(
            left=0.14,
            right=0.98,
            bottom=0.15,
            top=0.62
        )

        save_fig(
            fig,
            outdir,
            f"roundwise_{col}"
        )


def plot_round_metrics(
    df: pd.DataFrame,
    outdir: str
):
    _multi_method_round_plot(
        df,
        MAIN_METRICS,
        outdir
    )


def plot_communication_metrics(
    df: pd.DataFrame,
    outdir: str
):
    _multi_method_round_plot(
        df,
        COMMUNICATION_METRICS,
        outdir
    )


def plot_fedbhd2_weights(
    score_df: pd.DataFrame,
    outdir: str,
    max_clients=15
):
    if score_df.empty:
        return

    counts = (
        score_df
        .groupby("client_id")
        .size()
        .sort_values(
            ascending=False
        )
    )

    keep = (
        counts
        .head(max_clients)
        .index
        .tolist()
    )

    d = score_df[
        score_df["client_id"]
        .isin(keep)
    ].copy()

    max_round = int(
        score_df["round"].max()
    )

    fig, ax = plt.subplots(
        figsize=(24, 16)
    )

    for cid, g in d.groupby("client_id"):

        g = g.sort_values(
            "round"
        )

        draw_curve(
            ax,
            g["round"].to_numpy(),
            g["aggregation_weight"].to_numpy(),
            f"Client {int(cid)+1}"
        )

    ax.set_xlabel(
        "Round",
        fontsize=60
    )

    ax.set_ylabel(
        "FedBHD2 Aggregation Weight",
        fontsize=60
    )

    ax.set_xlim(
        1,
        max_round
    )

    ax.set_xticks(
        round_ticks(max_round)
    )

    clean_axes(ax)

    # Smaller than 50 because up to 15 clients may appear
    legend_top(
        ax,
        min(len(keep), 15),
        fontsize=38
    )

    fig.subplots_adjust(
        left=0.14,
        right=0.98,
        bottom=0.15,
        top=0.55
    )

    save_fig(
        fig,
        outdir,
        "fedbhd2_client_weights"
    )


def plot_detection(
    df: pd.DataFrame,
    outdir: str
):
    if df.empty:
        return

    max_round = int(
        df["round"].max()
    )

    for col, ylabel in [
        ("bcr", "BCR"),
        ("msr", "MSR"),
        ("dqs", "DQS")
    ]:

        if col not in df.columns:
            continue

        fig, ax = plt.subplots(
            figsize=(20, 14)
        )

        g = df.sort_values(
            "round"
        )

        draw_curve(
            ax,
            g["round"].to_numpy(),
            g[col].to_numpy(),
            ylabel
        )

        ax.set_xlabel(
            "Round",
            fontsize=60
        )

        ax.set_ylabel(
            ylabel,
            fontsize=60
        )

        ax.set_xlim(
            1,
            max_round
        )

        ax.set_xticks(
            round_ticks(max_round)
        )

        ax.set_ylim(
            -0.02,
            1.02
        )

        clean_axes(ax)

        legend_top(
            ax,
            1,
            fontsize=50
        )

        fig.subplots_adjust(
            left=0.14,
            right=0.98,
            bottom=0.15,
            top=0.80
        )

        save_fig(
            fig,
            outdir,
            f"fedbhd2_{col}"
        )