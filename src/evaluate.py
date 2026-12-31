import gc
import json
import os
import time
import warnings
import joblib
import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from src.data_io import (
    ARTIFACTS_DIR,
    BEST_MODELS_PARQUET_PATH,
    EVAL_COMPARISON_PARQUET_PATH,
    EVAL_PER_CLASS_F1_PARQUET_PATH,
    EVAL_SUMMARY_JSON_PATH,
    PCA95_JOBLIB_PATH,
    SEED,
    TEST_ENG_PARQUET_PATH,
    TEST_SCALED_PARQUET_PATH,
    TUNING_SUMMARY_JSON_PATH,
    configure_pandas_and_seeds,
    save_json_artifact,
    save_parquet_artifact,
)
from src.stats_plots import _apply_clean_title


def _load_test_xy(
    parquet_path: str,
    class_to_idx: dict[str, int],
    target_col: str = "Attack",
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    feature_names = [col for col in df.columns if col != target_col]
    y = df[target_col].astype(str).map(class_to_idx).to_numpy(dtype=np.int32)
    X = np.ascontiguousarray(
        df.loc[:, feature_names].to_numpy(dtype=np.float32, copy=True)
    )
    del df
    gc.collect()
    return X, y, feature_names


def _predict_and_score(
    est,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_classes: int,
    extra_transform_sec: float = 0.0,
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.perf_counter()
        y_pred = np.asarray(est.predict(X_test)).reshape(-1).astype(np.int32)
        predict_sec = time.perf_counter() - t0
        y_proba = np.asarray(est.predict_proba(X_test), dtype=np.float64)

    row_sums = np.clip(y_proba.sum(axis=1, keepdims=True), 1e-15, None)
    y_proba = y_proba / row_sums

    total_infer_sec = float(extra_transform_sec) + float(predict_sec)
    infer_us = (total_infer_sec / float(len(y_test))) * 1_000_000.0
    labels = list(range(n_classes))

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    per_class_f1 = np.asarray(
        f1_score(y_test, y_pred, labels=labels, average=None, zero_division=0),
        dtype=np.float64,
    )
    roc_macro = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro"))
    roc_weighted = float(roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted"))

    metrics = {
        "Test_Infer_Time_Sec": round(total_infer_sec, 4),
        "Infer_us_Per_Sample": round(infer_us, 4),
        "Accuracy": round(acc, 6),
        "Precision_Macro": round(prec_macro, 6),
        "Precision_Weighted": round(prec_weighted, 6),
        "Recall_Macro": round(rec_macro, 6),
        "Recall_Weighted": round(rec_weighted, 6),
        "F1_Macro": round(f1_macro, 6),
        "F1_Weighted": round(f1_weighted, 6),
        "ROC_AUC_OvR_Macro": round(roc_macro, 6),
        "ROC_AUC_OvR_Weighted": round(roc_weighted, 6),
    }
    return metrics, per_class_f1, y_pred, y_proba


def _compute_normalized_cm(
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
) -> pd.DataFrame:
    labels = list(range(len(class_names)))
    cm = confusion_matrix(y_test, y_pred, labels=labels, normalize="true")
    return pd.DataFrame(cm, index=class_names, columns=class_names)


def _compute_ovr_roc_curves(
    y_test: np.ndarray,
    y_proba: np.ndarray,
    class_names: list[str],
    max_points: int = 300,
) -> dict[str, dict]:
    curves: dict[str, dict] = {}
    for cls_idx, cls_name in enumerate(class_names):
        y_bin = (y_test == cls_idx).astype(np.int32)
        fpr, tpr, _ = roc_curve(y_bin, y_proba[:, cls_idx])
        auc_val = float(auc(fpr, tpr))
        if len(fpr) > max_points:
            idx = np.unique(np.linspace(0, len(fpr) - 1, max_points, dtype=np.int64))
            fpr = fpr[idx]
            tpr = tpr[idx]
        curves[cls_name] = {
            "fpr": [round(float(v), 6) for v in fpr],
            "tpr": [round(float(v), 6) for v in tpr],
            "auc": round(auc_val, 6),
        }
    return curves


def _extract_top_importances(
    est,
    feature_names: list[str],
    X_test: np.ndarray,
    y_test: np.ndarray,
    top_k: int = 15,
    seed: int = SEED,
) -> pd.DataFrame:
    if hasattr(est, "feature_importances_"):
        raw_imp = np.asarray(est.feature_importances_, dtype=np.float64)
    else:
        n_rows = int(len(y_test))
        if n_rows > 5_000:
            X_sub, _, y_sub, _ = train_test_split(
                X_test,
                y_test,
                train_size=5_000,
                stratify=y_test,
                random_state=seed,
            )
        else:
            X_sub, y_sub = X_test, y_test
        perm = permutation_importance(
            est,
            X_sub,
            y_sub,
            scoring="f1_macro",
            n_repeats=3,
            n_jobs=-1,
            random_state=seed,
        )
        raw_imp = np.maximum(np.asarray(perm.importances_mean, dtype=np.float64), 0.0)

    pos_imp = np.maximum(raw_imp, 0.0)
    total_imp = float(pos_imp.sum())
    pct_imp = (pos_imp / total_imp) * 100.0 if total_imp > 0.0 else np.zeros_like(pos_imp)
    df_imp = (
        pd.DataFrame(
            {
                "Feature": feature_names,
                "Importance_Raw": np.round(raw_imp, 6),
                "Importance_Pct": np.round(pct_imp, 4),
            }
        )
        .sort_values("Importance_Pct", ascending=False)
        .head(top_k)
        .reset_index(drop=True)
    )
    return df_imp


def _resolve_model_path(row: pd.Series) -> str:
    artifact_path = str(row["Artifact_Path"])
    if os.path.isfile(artifact_path):
        return artifact_path
    return os.path.join(ARTIFACTS_DIR, str(row["Artifact_File"]))


def evaluate_test_models(seed: int = SEED) -> dict:
    configure_pandas_and_seeds(seed)
    with open(TUNING_SUMMARY_JSON_PATH, "r", encoding="utf-8") as handle:
        tuning_summary = json.load(handle)

    class_names = [str(c) for c in tuning_summary["class_names"]]
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    n_classes = len(class_names)
    best_models_df = pd.read_parquet(BEST_MODELS_PARQUET_PATH, engine="pyarrow")

    comparison_rows: list[dict] = []
    per_class_rows: list[dict] = []
    top_model_name = ""
    top_f1_macro = -1.0
    top_cm_df = pd.DataFrame()
    top_roc_curves: dict[str, dict] = {}
    baseline_cm_df = pd.DataFrame()
    best_tree_name = ""
    best_tree_path = ""
    best_tree_f1 = -1.0
    test_row_count = 0

    def _record_eval(row: pd.Series, X_mat: np.ndarray, y_vec: np.ndarray, extra_sec: float) -> float:
        nonlocal top_model_name, top_f1_macro, top_cm_df, top_roc_curves, baseline_cm_df
        model_name = str(row["Model"])
        model_path = _resolve_model_path(row)
        assert os.path.isfile(model_path)
        est = joblib.load(model_path)
        metrics, per_cls, y_pred, y_proba = _predict_and_score(
            est,
            X_mat,
            y_vec,
            n_classes=n_classes,
            extra_transform_sec=extra_sec,
        )
        del est
        size_mb = round(os.path.getsize(model_path) / (1024 ** 2), 4)
        comp_row = {
            "Model": model_name,
            "Family": str(row["Family"]),
            "Representation": str(row["Representation"]),
            "Train_Time_Sec": float(row["Train_Time_Sec"]),
            **metrics,
            "Model_Size_MB": size_mb,
        }
        comparison_rows.append(comp_row)
        cls_row = {"Model": model_name}
        for cls_idx, cls_name in enumerate(class_names):
            cls_row[cls_name] = round(float(per_cls[cls_idx]), 6)
        per_class_rows.append(cls_row)

        if model_name == "LogisticRegression_Scaled":
            baseline_cm_df = _compute_normalized_cm(y_vec, y_pred, class_names)
        if metrics["F1_Macro"] > top_f1_macro:
            top_f1_macro = float(metrics["F1_Macro"])
            top_model_name = model_name
            top_cm_df = _compute_normalized_cm(y_vec, y_pred, class_names)
            top_roc_curves = _compute_ovr_roc_curves(y_vec, y_proba, class_names)

        del y_pred, y_proba
        gc.collect()
        return float(metrics["F1_Macro"])

    eng_models = best_models_df.loc[best_models_df["Representation"] == "engineered"]
    top_importance_df = pd.DataFrame()
    if not eng_models.empty:
        X_test_eng, y_test, eng_feature_names = _load_test_xy(TEST_ENG_PARQUET_PATH, class_to_idx)
        test_row_count = int(len(y_test))
        for _, row in eng_models.iterrows():
            f1_val = _record_eval(row, X_test_eng, y_test, extra_sec=0.0)
            if f1_val > best_tree_f1:
                best_tree_f1 = f1_val
                best_tree_name = str(row["Model"])
                best_tree_path = _resolve_model_path(row)
        if best_tree_path:
            best_tree_est = joblib.load(best_tree_path)
            top_importance_df = _extract_top_importances(
                best_tree_est,
                eng_feature_names,
                X_test_eng,
                y_test,
                top_k=15,
                seed=seed,
            )
            del best_tree_est
        del X_test_eng, y_test
        gc.collect()

    scaled_models = best_models_df.loc[best_models_df["Representation"] == "scaled"]
    pca_models = best_models_df.loc[best_models_df["Representation"] == "pca95"]
    pca_transform_sec = 0.0
    if not scaled_models.empty or not pca_models.empty:
        X_test_scaled, y_test_s, _ = _load_test_xy(TEST_SCALED_PARQUET_PATH, class_to_idx)
        if test_row_count == 0:
            test_row_count = int(len(y_test_s))
        for _, row in scaled_models.iterrows():
            _record_eval(row, X_test_scaled, y_test_s, extra_sec=0.0)

        if not pca_models.empty:
            pca_95 = joblib.load(PCA95_JOBLIB_PATH)
            t0 = time.perf_counter()
            X_test_pca = np.ascontiguousarray(
                pca_95.pca_.transform(X_test_scaled).astype(np.float32, copy=False)
            )
            pca_transform_sec = time.perf_counter() - t0
            del pca_95, X_test_scaled
            gc.collect()
            for _, row in pca_models.iterrows():
                _record_eval(row, X_test_pca, y_test_s, extra_sec=pca_transform_sec)
            del X_test_pca
        else:
            del X_test_scaled
        del y_test_s
        gc.collect()

    comparison_df = (
        pd.DataFrame(comparison_rows)
        .sort_values("F1_Macro", ascending=False)
        .reset_index(drop=True)
    )
    model_order = comparison_df["Model"].tolist()
    per_class_f1_df = (
        pd.DataFrame(per_class_rows)
        .set_index("Model")
        .reindex(model_order)
        .reset_index()
    )

    save_parquet_artifact(comparison_df, EVAL_COMPARISON_PARQUET_PATH)
    save_parquet_artifact(per_class_f1_df, EVAL_PER_CLASS_F1_PARQUET_PATH)
    save_json_artifact(
        {
            "seed": int(seed),
            "test_row_count": test_row_count,
            "top_model_name": top_model_name,
            "best_tree_model_name": best_tree_name,
            "pca_transform_time_sec": round(pca_transform_sec, 4),
            "comparison": comparison_df.to_dict(orient="records"),
            "per_class_f1": per_class_f1_df.to_dict(orient="records"),
            "top_feature_importances": top_importance_df.to_dict(orient="records"),
            "top_roc_auc_by_class": {k: v["auc"] for k, v in top_roc_curves.items()},
        },
        EVAL_SUMMARY_JSON_PATH,
    )
    return {
        "comparison_df": comparison_df,
        "per_class_f1_df": per_class_f1_df,
        "top_model_name": top_model_name,
        "top_cm_df": top_cm_df,
        "baseline_cm_df": baseline_cm_df,
        "top_roc_curves": top_roc_curves,
        "top_importance_df": top_importance_df,
        "pca_transform_time_sec": round(pca_transform_sec, 4),
    }


def plot_per_class_f1_heatmap(per_class_f1_df: pd.DataFrame) -> Figure:
    data = per_class_f1_df.set_index("Model")
    fig, ax = plt.subplots(figsize=(11.5, max(4.5, 0.55 * len(data) + 1.8)))
    sns.heatmap(
        data,
        annot=True,
        fmt=".3f",
        cmap="YlGnBu",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.4,
        linecolor="white",
        cbar_kws={"shrink": 0.8, "label": "F1 Score"},
        ax=ax,
    )
    ax.set_xlabel("Attack Class")
    ax.set_ylabel("Model Variant")
    ax.tick_params(axis="x", rotation=25)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _apply_clean_title(ax, "Per Class F1 Score Across Models")
    fig.tight_layout()
    return fig


def plot_normalized_confusion_matrix(cm_df: pd.DataFrame, title: str) -> Figure:
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"shrink": 0.78, "label": "Row Normalized Recall"},
        ax=ax,
    )
    ax.set_xlabel("Predicted Attack Class")
    ax.set_ylabel("True Attack Class")
    ax.tick_params(axis="x", rotation=30)
    ax.tick_params(axis="y", rotation=0)
    for lbl in ax.get_xticklabels():
        lbl.set_ha("right")
    _apply_clean_title(ax, title)
    fig.tight_layout()
    return fig


def plot_multiclass_roc_curves(roc_curves: dict[str, dict]) -> Figure:
    palette = sns.color_palette("tab10", n_colors=max(len(roc_curves), 1))
    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    for idx, (cls_name, info) in enumerate(roc_curves.items()):
        ax.plot(
            info["fpr"],
            info["tpr"],
            linewidth=1.6,
            color=palette[idx],
            label=f"{cls_name} (AUC={info['auc']:.4f})",
        )
    ax.plot([0.0, 1.0], [0.0, 1.0], linestyle="--", linewidth=1.0, color="gray", label="Random")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", frameon=False, fontsize=8.5)
    _apply_clean_title(ax, "One vs Rest ROC Curves Top Model")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_f1_vs_inference_tradeoff(comparison_df: pd.DataFrame) -> Figure:
    colors = [
        "darkorange" if str(rep) == "pca95" else "steelblue"
        for rep in comparison_df["Representation"]
    ]
    fig, ax = plt.subplots(figsize=(9.8, 5.6))
    ax.scatter(
        comparison_df["Infer_us_Per_Sample"],
        comparison_df["F1_Macro"],
        s=95,
        c=colors,
        edgecolors="white",
        linewidth=0.8,
        zorder=3,
    )
    for row in comparison_df.itertuples(index=False):
        ax.annotate(
            str(row.Model),
            (float(row.Infer_us_Per_Sample), float(row.F1_Macro)),
            xytext=(7, 4),
            textcoords="offset points",
            fontsize=8.0,
            color="black",
        )
    ax.set_xscale("log")
    ax.set_ylim(max(0.0, float(comparison_df["F1_Macro"].min()) - 0.08), 1.05)
    ax.set_xlabel("Per Sample Inference Time (Microseconds, Log Scale)")
    ax.set_ylabel("Test Macro F1")
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    handles = [
        Patch(facecolor="steelblue", label="Full Features"),
        Patch(facecolor="darkorange", label="PCA95 Features"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=False)
    _apply_clean_title(ax, "Test Macro F1 vs Inference Time Tradeoff")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def plot_top_feature_importance(importance_df: pd.DataFrame) -> Figure:
    ordered = importance_df.sort_values("Importance_Pct", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(9.8, 6.2))
    bars = ax.barh(ordered["Feature"], ordered["Importance_Pct"], color="steelblue", edgecolor="none")
    max_val = float(ordered["Importance_Pct"].max()) if not ordered.empty else 1.0
    ax.set_xlim(0.0, max_val * 1.18 if max_val > 0.0 else 1.0)
    for bar, pct in zip(bars, ordered["Importance_Pct"]):
        val = float(pct)
        ax.text(
            val + (max_val * 0.012 if max_val > 0.0 else 0.01),
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:.2f}%",
            va="center",
            ha="left",
            fontsize=8.2,
            color="black",
        )
    ax.set_xlabel("Relative Importance (%)")
    ax.set_ylabel("Feature")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    _apply_clean_title(ax, "Top 15 Feature Importances Best Tree Model")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig
