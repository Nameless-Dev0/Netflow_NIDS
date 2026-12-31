import inspect
import re
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns

PROTOCOL_LABELS = {
    1: "ICMP 1",
    2: "IGMP 2",
    6: "TCP 6",
    17: "UDP 17",
    58: "ICMPv6 58",
}

TITLE_PATTERN = re.compile(r"^[A-Za-z0-9 ]+$")


def _apply_clean_title(ax: Axes, title: str) -> None:
    if not TITLE_PATTERN.fullmatch(title):
        raise ValueError(f"Invalid plot title: {title}")
    ax.set_title(title, fontweight="normal", pad=12)


def _format_protocol_label(proto_val) -> str:
    ival = int(round(float(proto_val)))
    return PROTOCOL_LABELS.get(ival, f"Proto {ival}")


def _format_l7_label(l7_val) -> str:
    fval = float(l7_val)
    if np.isfinite(fval) and abs(fval - round(fval)) < 1e-4:
        return f"L7 {int(round(fval))}"
    return f"L7 {fval:.3f}"


def sample_stratified_for_plots(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "Attack",
    max_per_class: int = 20_000,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    needed_cols = [col for col in feature_cols if col in df.columns] + [target_col]
    class_counts = df[target_col].value_counts(dropna=False).sort_values(ascending=False)

    sampled_parts = []
    meta_rows = []
    for cls_name, full_count in class_counts.items():
        mask = (df[target_col] == cls_name).to_numpy()
        cls_positions = np.flatnonzero(mask)
        n_full = int(full_count)
        n_take = min(n_full, max_per_class)
        if n_full > n_take:
            chosen = rng.choice(cls_positions, size=n_take, replace=False)
            chosen.sort()
        else:
            chosen = cls_positions
        sampled_parts.append(df.iloc[chosen].loc[:, needed_cols])
        meta_rows.append(
            {
                "Attack": str(cls_name),
                "Full_Dataset_Count": n_full,
                "Plot_Sample_Count": int(n_take),
                "Sample_Coverage_Pct": round((n_take / n_full) * 100.0, 2) if n_full > 0 else 0.0,
                "Seed": int(seed),
            }
        )

    sampled_df = pd.concat(sampled_parts, ignore_index=True)
    sample_counts_df = pd.DataFrame(meta_rows)
    return sampled_df, sample_counts_df


def plot_attack_distribution(class_dist_df: pd.DataFrame) -> Figure:
    ordered = class_dist_df.sort_values("Count", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.barh(ordered["Attack"], ordered["Count"], color="steelblue", edgecolor="none")
    ax.set_xscale("log")
    max_val = float(ordered["Count"].max()) if len(ordered) > 0 else 1.0
    ax.set_xlim(right=max_val * 5.0)
    ax.set_xlabel("Flow Count (Log Scale)")
    ax.set_ylabel("Attack Class")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for bar, count_val, pct_val in zip(bars, ordered["Count"], ordered["Percentage"]):
        label_text = f"{int(count_val):,} ({pct_val:.2f}%)"
        ax.text(
            float(count_val) * 1.15,
            bar.get_y() + bar.get_height() / 2.0,
            label_text,
            va="center",
            ha="left",
            fontsize=8.5,
            color="black",
        )

    _apply_clean_title(ax, "Attack Class Distribution Log Scale")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def _plot_stacked_protocol_share(
    df: pd.DataFrame,
    proto_col: str,
    label_fn,
    top_k: int,
    title: str,
    legend_title: str,
    target_col: str = "Attack",
) -> Figure:
    class_order = list(
        df[target_col].value_counts(dropna=False).sort_values(ascending=True).index
    )
    top_values = list(
        df[proto_col].value_counts(dropna=False).sort_values(ascending=False).head(top_k).index
    )

    counts = (
        df.groupby([target_col, proto_col], observed=True)
        .size()
        .unstack(fill_value=0)
        .reindex(index=class_order, fill_value=0)
    )

    share_dict = {}
    kept_cols = [val for val in top_values if val in counts.columns]
    for val in kept_cols:
        share_dict[label_fn(val)] = counts[val].astype(np.float64)

    other_cols = [val for val in counts.columns if val not in kept_cols]
    if other_cols:
        share_dict["Other"] = counts[other_cols].sum(axis=1).astype(np.float64)

    share_df = pd.DataFrame(share_dict, index=class_order)
    row_sums = share_df.sum(axis=1).replace(0, np.nan)
    pct_df = share_df.div(row_sums, axis=0).fillna(0.0) * 100.0

    colors = sns.color_palette("deep", n_colors=pct_df.shape[1])
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    left_vals = np.zeros(len(pct_df), dtype=np.float64)
    y_labels = [str(idx) for idx in pct_df.index]

    for idx, col_name in enumerate(pct_df.columns):
        vals = pct_df[col_name].to_numpy(dtype=np.float64)
        ax.barh(y_labels, vals, left=left_vals, color=colors[idx], label=col_name)
        left_vals = left_vals + vals

    ax.set_xlim(0.0, 100.0)
    ax.set_xlabel("Share Within Attack Class (%)")
    ax.set_ylabel("Attack Class")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(
        title=legend_title,
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
    )
    _apply_clean_title(ax, title)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_top_transport_protocols(
    df: pd.DataFrame,
    top_k: int = 4,
    target_col: str = "Attack",
) -> Figure:
    return _plot_stacked_protocol_share(
        df=df,
        proto_col="PROTOCOL",
        label_fn=_format_protocol_label,
        top_k=top_k,
        title="Top Transport Protocols by Attack Class",
        legend_title="Protocol",
        target_col=target_col,
    )


def plot_top_application_protocols(
    df: pd.DataFrame,
    top_k: int = 5,
    target_col: str = "Attack",
) -> Figure:
    return _plot_stacked_protocol_share(
        df=df,
        proto_col="L7_PROTO",
        label_fn=_format_l7_label,
        top_k=top_k,
        title="Top Application Protocols by Attack Class",
        legend_title="L7 Protocol",
        target_col=target_col,
    )


def _plot_feature_boxplot(
    sample_df: pd.DataFrame,
    feature_col: str,
    y_label: str,
    title: str,
    use_symlog: bool,
    target_col: str = "Attack",
    y_limits: tuple[float, float] | None = None,
    class_order: list[str] | None = None,
) -> Figure:
    if class_order is None:
        resolved_order = [
            str(cls_name)
            for cls_name in sample_df[target_col].value_counts(dropna=False).sort_values(ascending=False).index
        ]
    else:
        present = set(sample_df[target_col].astype(str).unique())
        resolved_order = [str(cls_name) for cls_name in class_order if str(cls_name) in present]
    groups = [
        sample_df.loc[sample_df[target_col].astype(str) == cls_name, feature_col]
        .dropna()
        .to_numpy(dtype=np.float64)
        for cls_name in resolved_order
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    label_key = "tick_labels" if "tick_labels" in inspect.signature(ax.boxplot).parameters else "labels"
    bp_kwargs = {
        label_key: resolved_order,
        "whis": (5, 95),
        "showfliers": False,
        "patch_artist": True,
        "medianprops": {"color": "black", "linewidth": 1.4},
        "whiskerprops": {"color": "dimgray", "linewidth": 1.0},
        "capprops": {"color": "dimgray", "linewidth": 1.0},
    }
    bp = ax.boxplot(groups, **bp_kwargs)
    for box in bp["boxes"]:
        box.set(facecolor="steelblue", edgecolor="black", alpha=0.75, linewidth=0.8)

    if use_symlog:
        ax.set_yscale("symlog", linthresh=10.0)
    if y_limits is not None:
        ax.set_ylim(y_limits)

    ax.set_xlabel("Attack Class")
    ax.set_ylabel(y_label)
    ax.tick_params(axis="x", rotation=25)
    for tick_label in ax.get_xticklabels():
        tick_label.set_ha("right")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    _apply_clean_title(ax, title)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_flow_duration_distribution(
    sample_df: pd.DataFrame,
    class_order: list[str] | None = None,
) -> Figure:
    return _plot_feature_boxplot(
        sample_df=sample_df,
        feature_col="FLOW_DURATION_MILLISECONDS",
        y_label="Duration (ms, Symlog Scale)",
        title="Flow Duration Milliseconds by Attack Class",
        use_symlog=True,
        class_order=class_order,
    )


def plot_inbound_bytes_distribution(
    sample_df: pd.DataFrame,
    class_order: list[str] | None = None,
) -> Figure:
    return _plot_feature_boxplot(
        sample_df=sample_df,
        feature_col="IN_BYTES",
        y_label="Inbound Bytes (Symlog Scale)",
        title="Inbound Bytes Distribution by Attack Class",
        use_symlog=True,
        class_order=class_order,
    )


def plot_outbound_bytes_distribution(
    sample_df: pd.DataFrame,
    class_order: list[str] | None = None,
) -> Figure:
    return _plot_feature_boxplot(
        sample_df=sample_df,
        feature_col="OUT_BYTES",
        y_label="Outbound Bytes (Symlog Scale)",
        title="Outbound Bytes Distribution by Attack Class",
        use_symlog=True,
        class_order=class_order,
    )


def plot_min_ttl_distribution(
    sample_df: pd.DataFrame,
    class_order: list[str] | None = None,
) -> Figure:
    return _plot_feature_boxplot(
        sample_df=sample_df,
        feature_col="MIN_TTL",
        y_label="Minimum TTL",
        title="Minimum TTL Distribution by Attack Class",
        use_symlog=False,
        y_limits=(0.0, 265.0),
        class_order=class_order,
    )


def plot_correlation_heatmap(
    corr_df: pd.DataFrame,
    title: str,
) -> Figure:
    mask = np.triu(np.ones_like(corr_df.to_numpy(), dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    sns.heatmap(
        corr_df,
        mask=mask,
        cmap="coolwarm",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=True,
        annot=False,
        linewidths=0.25,
        linecolor="white",
        cbar_kws={"shrink": 0.72, "label": "Correlation"},
        ax=ax,
    )
    ax.tick_params(axis="x", labelsize=7.5, rotation=90)
    ax.tick_params(axis="y", labelsize=7.5, rotation=0)
    _apply_clean_title(ax, title)
    fig.tight_layout()
    return fig


def plot_mutual_information_bars(mi_df: pd.DataFrame) -> Figure:
    ordered = mi_df.sort_values("Mutual_Information", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    bars = ax.barh(
        ordered["Feature"],
        ordered["Mutual_Information"],
        color="steelblue",
        edgecolor="none",
    )
    max_val = float(ordered["Mutual_Information"].max()) if len(ordered) > 0 else 1.0
    ax.set_xlim(right=max_val * 1.18 if max_val > 0 else 1.0)
    ax.set_xlabel("Mutual Information (nats)")
    ax.set_ylabel("Feature")
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    for bar, score in zip(bars, ordered["Mutual_Information"]):
        ax.text(
            float(score) + (max_val * 0.012 if max_val > 0 else 0.01),
            bar.get_y() + bar.get_height() / 2.0,
            f"{float(score):.3f}",
            va="center",
            ha="left",
            fontsize=7.5,
            color="black",
        )

    _apply_clean_title(ax, "Feature Mutual Information Scores with Attack")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_chi_square_bars(chi2_df: pd.DataFrame) -> Figure:
    ordered = chi2_df.sort_values("Chi2_Statistic", ascending=True).reset_index(drop=True)
    safe_vals = np.maximum(ordered["Chi2_Statistic"].to_numpy(dtype=np.float64), 1.0)
    fig, ax = plt.subplots(figsize=(10.0, 7.5))
    ax.barh(ordered["Feature"], safe_vals, color="steelblue", edgecolor="none")
    ax.set_xscale("log")
    ax.set_xlabel("Chi-Square Statistic (Log Scale)")
    ax.set_ylabel("Feature")
    ax.tick_params(axis="y", labelsize=8.0)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    _apply_clean_title(ax, "Chi Square Statistics with Attack Log Scale")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_pca_cumulative_variance(
    pca_variance_df: pd.DataFrame,
    thresholds_df: pd.DataFrame,
) -> Figure:
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    ax.plot(
        pca_variance_df["Component"],
        pca_variance_df["Cumulative_Variance_Pct"],
        marker="o",
        markersize=4.0,
        linewidth=1.8,
        color="steelblue",
        label="Cumulative Variance",
    )

    ref_specs = [
        ("Variance_Ge_90Pct", 90.0, "dimgray", "90% Threshold"),
        ("Variance_Ge_95Pct", 95.0, "darkorange", "95% Threshold"),
        ("Variance_Ge_99Pct", 99.0, "seagreen", "99% Threshold"),
    ]
    thr_lookup = dict(
        zip(thresholds_df["Criterion"], thresholds_df["Components_Required"])
    )
    for crit, level, color_name, base_label in ref_specs:
        k_req = thr_lookup.get(crit)
        label_str = f"{base_label} (k={int(k_req)})" if k_req is not None else base_label
        ax.axhline(level, linestyle="--", linewidth=1.1, color=color_name, label=label_str)

    ax.set_ylim(0.0, 103.0)
    ax.set_xlim(1, int(pca_variance_df["Component"].max()))
    ax.set_xlabel("Number of Principal Components")
    ax.set_ylabel("Cumulative Explained Variance (%)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    _apply_clean_title(ax, "PCA Cumulative Explained Variance on Training Split")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_pca_scatter_2d(
    pca_sample_df: pd.DataFrame,
    target_col: str = "Attack",
    class_order: list[str] | None = None,
) -> Figure:
    present_classes = list(pca_sample_df[target_col].astype(str).unique())
    if class_order is None:
        resolved_order = sorted(present_classes)
    else:
        resolved_order = [str(c) for c in class_order if str(c) in set(present_classes)]

    colors = sns.color_palette("tab10", n_colors=max(len(resolved_order), 1))
    fig, ax = plt.subplots(figsize=(10.0, 6.0))
    atk_str = pca_sample_df[target_col].astype(str)

    for idx, cls_name in enumerate(resolved_order):
        mask = (atk_str == cls_name).to_numpy()
        ax.scatter(
            pca_sample_df.loc[mask, "PC1"],
            pca_sample_df.loc[mask, "PC2"],
            s=12,
            alpha=0.45,
            color=colors[idx],
            edgecolors="none",
            label=cls_name,
        )

    pc1_vals = pca_sample_df["PC1"].to_numpy(dtype=np.float64)
    pc2_vals = pca_sample_df["PC2"].to_numpy(dtype=np.float64)
    x_lo, x_hi = np.percentile(pc1_vals, [0.5, 99.5])
    y_lo, y_hi = np.percentile(pc2_vals, [0.5, 99.5])
    x_pad = max((x_hi - x_lo) * 0.05, 0.1)
    y_pad = max((y_hi - y_lo) * 0.05, 0.1)
    ax.set_xlim(x_lo - x_pad, x_hi + x_pad)
    ax.set_ylim(y_lo - y_pad, y_hi + y_pad)

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(
        title="Attack Class",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
        markerscale=2.0,
    )
    _apply_clean_title(ax, "First Two Principal Components by Attack Class")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_validation_macro_f1(best_df: pd.DataFrame) -> Figure:
    ordered = best_df.sort_values("Val_Macro_F1", ascending=True).reset_index(drop=True)
    bar_colors = [
        "darkorange" if str(rep) == "pca95" else "steelblue"
        for rep in ordered["Representation"]
    ]
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    bars = ax.barh(ordered["Model"], ordered["Val_Macro_F1"], color=bar_colors, edgecolor="none")
    for bar, score in zip(bars, ordered["Val_Macro_F1"]):
        val = float(score)
        ax.text(
            val + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.4f}",
            va="center",
            ha="left",
            fontsize=8.5,
            color="black",
        )
    ax.set_xlim(0.0, 1.08)
    ax.set_xlabel("Validation Macro F1")
    ax.set_ylabel("Model Variant")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    legend_handles = [
        Patch(facecolor="steelblue", label="Full Features"),
        Patch(facecolor="darkorange", label="PCA95 Features"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=False)
    _apply_clean_title(ax, "Validation Macro F1 Across Tuned Models")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig
