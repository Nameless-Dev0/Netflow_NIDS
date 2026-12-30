import inspect
import re
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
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
