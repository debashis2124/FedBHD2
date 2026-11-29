#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl

# ============================================================
# MANUSCRIPT-QUALITY PLOT SETTINGS
# Only visual settings are changed; experimental logic is unchanged.
# ============================================================
mpl.rcParams.update({
    "font.size": 40,
    "axes.titlesize": 40,
    "axes.labelsize": 40,
    "xtick.labelsize": 36,
    "ytick.labelsize": 36,
    "legend.fontsize": 30,
    "legend.title_fontsize": 30,
    "lines.linewidth": 4.0,
    "lines.markersize": 10,
    "axes.linewidth": 2.5,
    "xtick.major.width": 2.5,
    "ytick.major.width": 2.5,
    "xtick.major.size": 8,
    "ytick.major.size": 8,
    "savefig.dpi": 600,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

try:
    from scipy.interpolate import PchipInterpolator
except Exception:
    PchipInterpolator = None

METRICS = [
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
HIGHER_BETTER = {m for m, _ in METRICS if m not in {"fnr", "fpr", "loss"}}
DATASET_ORDER = ["mnist", "fashionmnist", "pathmnist", "ciciov2024"]
DATASET_LABEL = {
    "mnist": "MNIST",
    "fashionmnist": "Fashion-MNIST",
    "pathmnist": "PathMNIST",
    "ciciov2024": "CICIoV2024",
}
DATASET_DOMAIN = {
    "mnist": "General Vision",
    "fashionmnist": "General Vision",
    "pathmnist": "Healthcare",
    "ciciov2024": "Cybersecurity / V2X",
}



def parse_args():
    p = argparse.ArgumentParser(description="Combine and plot FedBHD2 comparison-matrix results")
    p.add_argument("--root", default="outputs/FedBHD2_4DATA_10R")
    p.add_argument("--plot-scope", choices=["all", "summary", "none"], default="all")
    return p.parse_args()


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.22, linestyle="--", linewidth=1.5)
    ax.tick_params(axis="both", which="major", labelsize=36, width=2.5, length=8)


def legend_top(ax, n):
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=min(3, max(1, n)),
        frameon=False,
        fontsize=30,
        columnspacing=0.7,
        handletextpad=0.4,
        labelspacing=0.25,
        borderaxespad=0.1,
    )


def smooth_numeric(x, y, n=300):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3 or PchipInterpolator is None or len(np.unique(x)) != len(x):
        return x, y
    xx = np.linspace(x.min(), x.max(), n)
    return xx, PchipInterpolator(x, y)(xx)


def draw_numeric(ax, x, y, label):
    sx, sy = smooth_numeric(x, y)
    if len(sx) == 0:
        return
    (line,) = ax.plot(sx, sy, linewidth=4.0, label=label)
    ax.plot(x, y, linestyle="None", marker="o", markersize=9, color=line.get_color())
    finite = np.isfinite(sy)
    if finite.any():
        base = 0.0 if np.nanmin(sy) >= 0 else np.nanmin(sy)
        ax.fill_between(sx[finite], base, sy[finite], color=line.get_color(), alpha=0.07)


def draw_categorical(ax, labels, y, label):
    x = np.arange(len(labels))
    y = np.asarray(y, dtype=float)
    (line,) = ax.plot(x, y, marker="o", linewidth=4.0, markersize=9, label=label)
    finite = np.isfinite(y)
    if finite.any():
        base = 0.0 if np.nanmin(y) >= 0 else np.nanmin(y)
        ax.fill_between(x[finite], base, y[finite], color=line.get_color(), alpha=0.07)
    ax.set_xticks(x, labels)


def save_fig(fig, out, stem):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out / f"{stem}.pdf",
        bbox_inches="tight",
        pad_inches=0.05,
    )
    fig.savefig(
        out / f"{stem}.png",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05,
    )
    plt.close(fig)


def load_scenarios(root):
    round_frames, scenario_rows, fedbhd2_frames = [], [], []
    for fp in sorted(root.rglob("round_metrics.csv")):
        scenario = fp.parent
        cfg_fp = scenario / "config.json"
        if not cfg_fp.exists():
            continue
        try:
            cfg = json.loads(cfg_fp.read_text())
            df = pd.read_csv(fp)
        except Exception as e:
            print(f"Skipping unreadable scenario {scenario}: {e}")
            continue
        df["scenario_dir"] = str(scenario)
        round_frames.append(df)

        sched_fp = scenario / "participation_schedule.csv"
        realized_client = np.nan
        realized_sample = np.nan
        if sched_fp.exists():
            sched = pd.read_csv(sched_fp)
            if not sched.empty:
                realized_client = sched["active_malicious_client_fraction"].mean()
                realized_sample = sched["active_malicious_sample_fraction"].mean()

        scenario_rows.append({
            "dataset": cfg.get("dataset_canonical", cfg.get("dataset")),
            "domain": cfg.get("domain", DATASET_DOMAIN.get(cfg.get("dataset_canonical", cfg.get("dataset")), "")),
            "task": cfg.get("task", ""),
            "clients_per_round": cfg.get("clients_per_round_resolved", cfg.get("clients_per_round")),
            "total_clients": cfg.get("total_clients_resolved", cfg.get("total_clients")),
            "malicious_percent": cfg.get("malicious_percent_resolved", 100 * cfg.get("malicious_fraction_resolved", 0)),
            "attack": cfg.get("attack", "none"),
            "rounds": cfg.get("rounds"),
            "realized_malicious_client_percent": 100 * realized_client if np.isfinite(realized_client) else np.nan,
            "realized_malicious_sample_percent": 100 * realized_sample if np.isfinite(realized_sample) else np.nan,
            "scenario_dir": str(scenario),
        })

        fed_fp = scenario / "fedbhd2_detection_metrics.csv"
        if fed_fp.exists():
            fd = pd.read_csv(fed_fp)
            fd["dataset"] = cfg.get("dataset_canonical", cfg.get("dataset"))
            fd["clients_per_round"] = cfg.get("clients_per_round_resolved", cfg.get("clients_per_round"))
            fd["malicious_percent"] = cfg.get("malicious_percent_resolved", 100 * cfg.get("malicious_fraction_resolved", 0))
            fd["attack"] = cfg.get("attack", "none")
            fd["scenario_dir"] = str(scenario)
            fedbhd2_frames.append(fd)

    if not round_frames:
        raise SystemExit(f"No round_metrics.csv files found under {root}")
    return (
        pd.concat(round_frames, ignore_index=True),
        pd.DataFrame(scenario_rows),
        pd.concat(fedbhd2_frames, ignore_index=True) if fedbhd2_frames else pd.DataFrame(),
    )


def build_summaries(all_rounds):
    # Ignore round 0 in all performance summaries.
    d = all_rounds[all_rounds["round"] > 0].copy()
    keys = ["dataset", "clients_per_round", "malicious_percent", "attack", "method", "scenario_dir"]

    maxr = d.groupby(keys)["round"].transform("max")
    final = d[d["round"] == maxr].copy()

    rows = []
    for key, g in d.groupby(keys, dropna=False):
        max_round = int(g["round"].max())
        late = g[g["round"] >= max(1, max_round - 2)]
        row = dict(zip(keys, key))
        row["last_round"] = max_round
        for metric, _ in METRICS:
            row[f"{metric}_mean"] = late[metric].mean()
            row[f"{metric}_std"] = late[metric].std(ddof=1) if len(late) > 1 else 0.0
        rows.append(row)
    last3 = pd.DataFrame(rows)
    return final, last3


def build_degradation(last3):
    rows = []
    clean = last3[(last3["malicious_percent"] == 0) & (last3["attack"] == "none")]
    attacks = sorted(x for x in last3["attack"].dropna().unique() if x != "none")
    for attack in attacks:
        attacked = last3[(last3["attack"] == attack) & (last3["malicious_percent"] > 0)]
        merged = attacked.merge(
            clean,
            on=["dataset", "clients_per_round", "method"],
            suffixes=("_attack", "_clean"),
        )
        for _, r in merged.iterrows():
            for metric, _ in METRICS:
                c = r[f"{metric}_mean_clean"]
                a = r[f"{metric}_mean_attack"]
                if metric in HIGHER_BETTER:
                    degradation = c - a
                    retention = a / c if np.isfinite(c) and abs(c) > 1e-12 else np.nan
                else:
                    degradation = a - c
                    retention = np.nan
                rows.append({
                    "dataset": r["dataset"],
                    "clients_per_round": r["clients_per_round"],
                    "method": r["method"],
                    "attack": attack,
                    "malicious_percent": r["malicious_percent_attack"],
                    "metric": metric,
                    "clean_value": c,
                    "attacked_value": a,
                    "degradation": degradation,
                    "retention_ratio": retention,
                })
    return pd.DataFrame(rows)


def plot_client_scaling(last3, outroot):
    for (ds, attack, pct), d in last3.groupby(["dataset", "attack", "malicious_percent"]):
        scenario_tag = "clean" if pct == 0 else f"{attack}_M{int(round(pct)):02d}"
        out = outroot / "client_scaling" / ds / scenario_tag
        for metric, ylabel in METRICS:
            col = f"{metric}_mean"
            fig, ax = plt.subplots(figsize=(14, 10))
            for method, g in d.groupby("method"):
                g = g.sort_values("clients_per_round")
                draw_numeric(ax, g["clients_per_round"], g[col], method)
            ax.set_xlabel("Participating Clients")
            ax.set_ylabel(ylabel)
            ax.set_xticks([10, 20, 30, 40, 50])
            clean_axes(ax); legend_top(ax, d["method"].nunique())
            fig.subplots_adjust(top=0.84)
            save_fig(fig, out, metric)


def plot_attack_robustness(last3, outroot):
    attacks = sorted(x for x in last3["attack"].unique() if x != "none")
    clean = last3[(last3["attack"] == "none") & (last3["malicious_percent"] == 0)]
    for attack in attacks:
        attacked = last3[last3["attack"] == attack]
        combo = pd.concat([clean, attacked], ignore_index=True)
        for (ds, clients), d in combo.groupby(["dataset", "clients_per_round"]):
            # Avoid duplicate clean rows if more than one attack was already collected.
            d = d.drop_duplicates(["method", "malicious_percent", "attack"])
            out = outroot / "attack_robustness" / attack / ds / f"C{int(clients):02d}"
            for metric, ylabel in METRICS:
                col = f"{metric}_mean"
                fig, ax = plt.subplots(figsize=(14, 10))
                for method, g in d.groupby("method"):
                    g = g.sort_values("malicious_percent")
                    draw_numeric(ax, g["malicious_percent"], g[col], method)
                ax.set_xlabel("Malicious Clients (%)")
                ax.set_ylabel(ylabel)
                ax.set_xticks([0, 5, 10, 20, 30])
                clean_axes(ax); legend_top(ax, d["method"].nunique())
                fig.subplots_adjust(top=0.84)
                save_fig(fig, out, metric)


def plot_dataset_comparison(last3, outroot):
    for (attack, pct, clients), d in last3.groupby(["attack", "malicious_percent", "clients_per_round"]):
        scenario_tag = "clean" if pct == 0 else f"{attack}_M{int(round(pct)):02d}"
        out = outroot / "dataset_comparison" / f"C{int(clients):02d}" / scenario_tag
        labels = [DATASET_LABEL[x] for x in DATASET_ORDER]
        for metric, ylabel in METRICS:
            col = f"{metric}_mean"
            fig, ax = plt.subplots(figsize=(14, 10))
            for method, g in d.groupby("method"):
                series = g.set_index("dataset")[col].reindex(DATASET_ORDER)
                draw_categorical(ax, labels, series.to_numpy(), method)
            ax.set_xlabel("Dataset")
            ax.set_ylabel(ylabel)
            clean_axes(ax); legend_top(ax, d["method"].nunique())
            ax.tick_params(axis="x", rotation=20)
            fig.subplots_adjust(top=0.84, bottom=0.18)
            save_fig(fig, out, metric)


def plot_degradation(deg, outroot):
    if deg.empty:
        return
    for (attack, ds, clients, metric), d in deg.groupby(["attack", "dataset", "clients_per_round", "metric"]):
        ylabel = next(lbl for m, lbl in METRICS if m == metric) + " Degradation"
        out = outroot / "clean_to_attack_degradation" / attack / ds / f"C{int(clients):02d}"
        fig, ax = plt.subplots(figsize=(14, 10))
        for method, g in d.groupby("method"):
            g = g.sort_values("malicious_percent")
            draw_numeric(ax, g["malicious_percent"], g["degradation"], method)
        ax.set_xlabel("Malicious Clients (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([5, 10, 20, 30])
        clean_axes(ax); legend_top(ax, d["method"].nunique())
        fig.subplots_adjust(top=0.84)
        save_fig(fig, out, metric)


def main():
    args = parse_args()
    root = Path(args.root)
    combined = root / "combined"
    combined.mkdir(parents=True, exist_ok=True)

    all_rounds, scenarios, fedbhd2 = load_scenarios(root)
    final, last3 = build_summaries(all_rounds)
    degradation = build_degradation(last3)

    pd.DataFrame([
        {"dataset": ds, "dataset_label": DATASET_LABEL[ds], "domain": DATASET_DOMAIN[ds]}
        for ds in DATASET_ORDER
    ]).to_csv(combined / "dataset_catalog.csv", index=False)

    all_rounds.to_csv(combined / "all_round_metrics.csv", index=False)
    scenarios.to_csv(combined / "scenario_overview.csv", index=False)
    final.to_csv(combined / "final_round_results.csv", index=False)
    last3.to_csv(combined / "last3_round_results.csv", index=False)
    degradation.to_csv(combined / "clean_vs_attack_degradation.csv", index=False)
    if not fedbhd2.empty:
        fedbhd2.to_csv(combined / "all_fedbhd2_detection_metrics.csv", index=False)

    # Long-format metric table makes filtering in Excel/R/Python straightforward.
    long_rows = []
    for _, r in last3.iterrows():
        base = {k: r[k] for k in ["dataset", "clients_per_round", "malicious_percent", "attack", "method"]}
        base["domain"] = DATASET_DOMAIN.get(r["dataset"], "")
        for metric, _ in METRICS:
            long_rows.append({**base, "metric": metric,
                              "mean_last3": r[f"{metric}_mean"],
                              "std_last3": r[f"{metric}_std"]})
    pd.DataFrame(long_rows).to_csv(combined / "all_metrics_long.csv", index=False)

    if args.plot_scope != "none":
        plotroot = combined / "plots"
        plot_client_scaling(last3, plotroot)
        plot_attack_robustness(last3, plotroot)
        if args.plot_scope == "all":
            plot_dataset_comparison(last3, plotroot)
            plot_degradation(degradation, plotroot)

    print(f"Scenarios found: {len(scenarios)}")
    print(f"Combined outputs: {combined.resolve()}")
    print("Key files:")
    for name in [
        "dataset_catalog.csv", "scenario_overview.csv", "all_round_metrics.csv", "final_round_results.csv",
        "last3_round_results.csv", "all_metrics_long.csv", "clean_vs_attack_degradation.csv",
    ]:
        print(" -", combined / name)


if __name__ == "__main__":
    main()
