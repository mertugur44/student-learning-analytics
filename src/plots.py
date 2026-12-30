"""Publication-quality static figures for Phase 2 analysis findings."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")


def plot_q1_consistency_vs_volume(
    summary_all: pd.DataFrame,
    test_all: dict[str, Any],
    cmh_all: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot pass rate and cohort size across the 4 within-course median Q1 groups."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = summary_all.copy()

    colors = ["#4c78a8", "#2ca02c", "#e45756", "#9d9d9d"]
    fig, ax = plt.subplots(figsize=(9.5, 5.0), dpi=160)
    x = np.arange(len(df))
    bars = ax.bar(
        x,
        df["pass_rate_pct"],
        color=colors,
        width=0.58,
        edgecolor="#222222",
        linewidth=0.7,
    )

    # Emphasize the two primary comparison bars
    for idx in (1, 2):
        bars[idx].set_linewidth(1.8)
        bars[idx].set_edgecolor("#111111")

    for bar, (_, row) in zip(bars, df.iterrows(), strict=True):
        label_txt = (
            f"{row['pass_rate_pct']:.1f}%\n"
            f"(n={int(row['n_registrations']):,}, {row['pct_of_cohort']:.1f}%)"
        )
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            label_txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold" if row["behavior_group"] in (
                "High Frequency / Low Volume",
                "Low Frequency / High Volume",
            ) else "normal",
        )

    short_labels = [
        "High Freq\nHigh Vol",
        "High Freq\nLow Vol*",
        "Low Freq\nHigh Vol*",
        "Low Freq\nLow Vol",
    ]
    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=10)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Pass Rate (% Pass or Distinction)")
    ax.set_title(
        "Q1: Consistency vs. Volume (First 60 Days, Within-Course Medians)",
        fontsize=12,
        fontweight="bold",
        pad=14,
    )
    ax.text(
        0.5,
        1.01,
        (
            f"*Primary comparison (High Freq/Low Vol vs. Low Freq/High Vol): "
            f"Δ={test_all['diff_pp']:+.2f} pp, OR={test_all['odds_ratio']:.2f}, "
            f"CMH OR={cmh_all['common_or']:.2f}"
        ),
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9,
        color="#444444",
    )

    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_q2_resource_usage(
    q2_results_all: pd.DataFrame,
    output_path: Path,
) -> Path:
    """Plot rank-biserial effect sizes for 60-day clicks vs. relative resource share."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = q2_results_all.sort_values("clicks_rank_biserial", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.2), dpi=160, sharey=True)
    y = np.arange(len(df))

    # Panel A: Clicks rank-biserial
    ax0 = axes[0]
    click_colors = ["#2ca02c" if v >= 0 else "#e45756" for v in df["clicks_rank_biserial"]]
    ax0.barh(
        y,
        df["clicks_rank_biserial"],
        color=click_colors,
        height=0.6,
        edgecolor="#222222",
        linewidth=0.6,
    )
    ax0.axvline(0.0, color="#222222", linewidth=0.9)
    for idx, row in df.iterrows():
        v = row["clicks_rank_biserial"]
        offset = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        ax0.text(v + offset, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax0.set_yticks(y)
    ax0.set_yticklabels(df["resource_group"], fontsize=10)
    ax0.set_xlim(-0.55, 0.55)
    ax0.set_xlabel("Rank-Biserial Correlation (r_rb)\n(+ = higher in Passed)")
    ax0.set_title("Total Clicks (0–60d)", fontsize=11, fontweight="bold")
    sns.despine(ax=ax0)

    # Panel B: Relative share rank-biserial
    ax1 = axes[1]
    share_colors = ["#4c78a8" if v >= 0 else "#f58518" for v in df["share_rank_biserial"]]
    ax1.barh(
        y,
        df["share_rank_biserial"],
        color=share_colors,
        height=0.6,
        edgecolor="#222222",
        linewidth=0.6,
    )
    ax1.axvline(0.0, color="#222222", linewidth=0.9)
    for idx, row in df.iterrows():
        v = row["share_rank_biserial"]
        offset = 0.015 if v >= 0 else -0.015
        ha = "left" if v >= 0 else "right"
        ax1.text(v + offset, idx, f"{v:+.3f}", va="center", ha=ha, fontsize=8.5)
    ax1.set_xlim(-0.55, 0.55)
    ax1.set_xlabel("Rank-Biserial Correlation (r_rb)\n(+ = higher share in Passed)")
    ax1.set_title("Relative Click Share Among Active Students", fontsize=11, fontweight="bold")
    sns.despine(ax=ax1)

    fig.suptitle(
        "Q2: Resource Engagement Effect Sizes — Passed vs. Not Passed (First 60 Days)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_q3_assessment_behavior(
    q3_all: dict[str, Any],
    output_path: Path,
) -> Path:
    """Plot pass rate by first assessment score band and by submission timeliness."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160, sharey=True)

    # Panel A: Score bands + Not Submitted & Banked context bars
    ax0 = axes[0]
    band_df = q3_all["score_band_summary"].copy()
    labels = ["Not\nSubmitted", "Banked\n(Prior)", *[str(b) for b in band_df["score_band"]]]
    rates = [
        q3_all["not_submitted_pass_rate_pct"],
        q3_all["banked_pass_rate_pct"],
        *band_df["pass_rate_pct"].tolist(),
    ]
    counts = [
        q3_all["n_not_submitted"],
        q3_all["n_banked"],
        *band_df["n"].tolist(),
    ]
    palette = ["#9d9d9d", "#b279a2", "#e45756", "#f58518", "#72b7b2", "#2ca02c"]

    x0 = np.arange(len(labels))
    bars0 = ax0.bar(x0, rates, color=palette, width=0.6, edgecolor="#222222", linewidth=0.7)
    for bar, r, n in zip(bars0, rates, counts, strict=True):
        ax0.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{r:.1f}%\n(n={int(n):,})",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax0.set_xticks(x0)
    ax0.set_xticklabels(labels, fontsize=9.5)
    ax0.set_ylim(0, 102)
    ax0.set_ylabel("Pass Rate (% Pass or Distinction)")
    ax0.set_title(
        f"First Assessment Score (Spearman ρ = {q3_all['spearman_rho']:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    sns.despine(ax=ax0)

    # Panel B: On Time vs Late across the 19 mixed presentations (excludes 3 100%-late CMA courses)
    ax1 = axes[1]
    late = q3_all["late_test"]
    cmh = q3_all["late_cmh"]
    lc = q3_all["late_confounding"]
    mixed_late_rate = lc["mixed_course_late_pass_rate_pct"]
    mixed_late_n = lc["mixed_course_late_rows"]
    mixed_diff_pp = late["pass_rate_a_pct"] - mixed_late_rate
    t_labels = ["Submitted\nOn Time", "Submitted Late\n(19 Mixed)"]
    t_rates = [late["pass_rate_a_pct"], mixed_late_rate]
    t_counts = [late["n_a"], mixed_late_n]
    x1 = np.arange(2)
    bars1 = ax1.bar(
        x1,
        t_rates,
        color=["#4c78a8", "#e45756"],
        width=0.45,
        edgecolor="#222222",
        linewidth=0.7,
    )
    for bar, r, n in zip(bars1, t_rates, t_counts, strict=True):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 1.5,
            f"{r:.1f}%\n(n={int(n):,})",
            ha="center",
            va="bottom",
            fontsize=9.5,
        )
    ax1.set_xticks(x1)
    ax1.set_xticklabels(t_labels, fontsize=10)
    ax1.set_title(
        f"Timeliness — 19 Mixed Courses (Δ={mixed_diff_pp:+.1f} pp, CMH OR={cmh['common_or']:.2f})",
        fontsize=10.5,
        fontweight="bold",
    )
    sns.despine(ax=ax1)

    fig.suptitle(
        "Q3: First Assessment Score & Timeliness vs. Course Outcome (60-Day Cohort)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_q4_student_profiles(
    profile_summary: pd.DataFrame,
    eval_pd: pd.DataFrame,
    selected_features: list[str],
    best_silhouette: float,
    output_path: Path,
) -> Path:
    """Plot stacked outcomes per profile and within-course z-score heatmap of cluster centroids."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(
        1, 2, figsize=(13.2, 5.2), dpi=160, gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    # Panel A: Stacked 100% outcome bar chart (active clusters + separate No Activity group)
    ax0 = axes[0]
    ps = profile_summary.copy()
    labels = [
        f"{row['profile_label']}\n(n={int(row['n_registrations']):,})"
        for _, row in ps.iterrows()
    ]
    y = np.arange(len(ps))
    outcomes = [
        ("distinction_pct", "Distinction", "#1f77b4"),
        ("pass_only_pct", "Pass", "#2ca02c"),
        ("fail_pct", "Fail", "#f58518"),
        ("withdrawn_pct", "Withdrawn (>60d)", "#e45756"),
    ]
    left = np.zeros(len(ps))
    for col, name, color in outcomes:
        vals = ps[col].to_numpy(dtype=float)
        ax0.barh(y, vals, left=left, label=name, color=color, height=0.58, edgecolor="white")
        left += vals

    for idx, row in ps.iterrows():
        ax0.text(
            101.5,
            idx,
            f"Pass: {row['pass_rate_pct']:.1f}%",
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
        )

    ax0.set_yticks(y)
    ax0.set_yticklabels(labels, fontsize=9)
    ax0.invert_yaxis()
    ax0.set_xlim(0, 120)
    ax0.set_xlabel("Share of Students (%)")
    ax0.set_title("Course Outcomes by Behavioral Profile", fontsize=11, fontweight="bold")
    ax0.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, -0.24),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )
    sns.despine(ax=ax0)

    # Panel B: Within-course z-score centroid heatmap (active clusters only)
    ax1 = axes[1]
    active_df = eval_pd[eval_pd["is_active_60"]].copy()
    active_df["log_clicks_per_day_60"] = np.log1p(active_df["clicks_per_active_day_60"])

    z_frame = active_df.groupby(["code_module", "code_presentation"])[selected_features].transform(
        lambda s: (s - s.mean()) / s.std(ddof=0) if s.std(ddof=0) > 0 else 0.0
    )
    z_frame["cluster_id"] = active_df["cluster_id"].to_numpy()
    active_labels = (
        ps[ps["is_active_60"]]
        .set_index("cluster_id")["profile_label"]
        .to_dict()
    )
    centroids = z_frame.groupby("cluster_id")[selected_features].mean()
    centroids.index = [active_labels[cid] for cid in centroids.index]

    pretty_cols = {
        "active_days_60": "Active Days",
        "log_clicks_per_day_60": "Clicks/Day\n(log1p)",
        "share_oucontent_60": "Content\nShare",
        "share_forumng_60": "Forum\nShare",
        "share_quiz_60": "Quiz\nShare",
    }
    centroids = centroids.rename(columns=pretty_cols)

    sns.heatmap(
        centroids,
        ax=ax1,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.5,
        vmax=1.5,
        annot=True,
        fmt=".2f",
        linewidths=0.6,
        cbar_kws={"label": "Mean Within-Course z-score"},
    )
    ax1.set_title(
        f"Active Cluster Feature Signatures (Silhouette = {best_silhouette:.3f})",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("")
    ax1.tick_params(axis="x", labelsize=9)
    ax1.tick_params(axis="y", labelsize=9, rotation=0)

    fig.suptitle(
        "Q4: Within-Course Standardized K-Means Profiles (First 60 Days, Active Cohort)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_q5_early_warning(
    metrics: pd.DataFrame,
    selected_model: str,
    output_path: Path,
) -> Path:
    """Compare methods on the 2014 test set: ROC-AUC and precision in the top-20% risk group."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order = ["dummy", "single_rule", "logistic_regression", "gbt", "selected_no_score"]
    names = {
        "dummy": "Baseline\n(no model)",
        "single_rule": "Single rule\n(active days)",
        "logistic_regression": "Logistic\nregression",
        "gbt": "GBT",
        "selected_no_score": "Selected model\nwithout score",
    }
    total = metrics[metrics["slice"] == "2014 Toplam"].set_index("method").loc[order]
    colors = ["#2ca02c" if m == selected_model else "#9d9d9d" for m in order]
    base_rate = float(total["base_rate"].iloc[0])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160)
    x = np.arange(len(order))
    panels = (
        ("roc_auc", "ROC-AUC (2014 test)", 0.5, "Random ranking = 0.50"),
        ("top20_precision", "Share truly at risk in top-20% group", base_rate, None),
    )
    for ax, (col, title, ref, ref_label) in zip(axes, panels, strict=True):
        vals = total[col].to_numpy(dtype=float)
        bars = ax.bar(x, vals, color=colors, edgecolor="#222222", linewidth=0.7, width=0.6)
        for bar, val in zip(bars, vals, strict=True):
            label = f"{val:.3f}" if col == "roc_auc" else f"{100 * val:.1f}%"
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, label, ha="center", fontsize=9)
        ax.axhline(
            ref,
            color="#e45756",
            linestyle="--",
            linewidth=1,
            label=ref_label or f"Test base rate = {100 * ref:.1f}%",
        )
        ax.set_xticks(x)
        ax.set_xticklabels([names[m] for m in order], fontsize=8.5)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=11)
        ax.legend(loc="lower right", fontsize=8.5)
    fig.suptitle(
        "Q5 Early warning at day 28: trained on 2013, evaluated once on 2014 "
        "(green = pre-selected model)",
        fontsize=11.5,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return output_path
