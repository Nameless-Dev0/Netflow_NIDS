import gc
import json
import os
import time
import warnings
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import ParameterGrid
from xgboost import XGBClassifier

try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None

from src.data_io import (
    ARTIFACTS_DIR,
    FEATURE_ENGINEER_JOBLIB_PATH,
    PCA95_JOBLIB_PATH,
    AUDIT_SUMMARY_JSON_PATH,
    BEST_MODELS_PARQUET_PATH,
    CLEANING_SPLIT_META_JSON_PATH,
    GRID_RESULTS_PARQUET_PATH,
    PREPROCESS_SUMMARY_JSON_PATH,
    TUNING_SUMMARY_JSON_PATH,
    RAW_PARQUET_PATH,
    ROBUST_SCALER_JOBLIB_PATH,
    SEED,
    TEST_ENG_PARQUET_PATH,
    TEST_PCA95_PARQUET_PATH,
    TEST_RAW_PARQUET_PATH,
    TEST_SCALED_PARQUET_PATH,
    TRAIN_ENG_PARQUET_PATH,
    TRAIN_PCA95_PARQUET_PATH,
    TRAIN_RAW_PARQUET_PATH,
    TRAIN_SCALED_PARQUET_PATH,
    VAL_ENG_PARQUET_PATH,
    VAL_PCA95_PARQUET_PATH,
    VAL_RAW_PARQUET_PATH,
    VAL_SCALED_PARQUET_PATH,
    configure_pandas_and_seeds,
    save_joblib_artifact,
    save_json_artifact,
    save_parquet_artifact,
)
from src.preprocess import (
    SPLIT_META_VERSION,
    fit_and_export_representations,
    prepare_or_load_raw_splits,
)

DEFAULT_REDUNDANT_DROP_COLS = ["MAX_IP_PKT_LEN", "RETRANSMITTED_IN_PKTS"]
TEST_PARQUET_PATHS = {
    TEST_RAW_PARQUET_PATH,
    TEST_ENG_PARQUET_PATH,
    TEST_SCALED_PARQUET_PATH,
    TEST_PCA95_PARQUET_PATH,
}


def ensure_prepared_splits() -> pd.DataFrame:
    raw_paths = (TRAIN_RAW_PARQUET_PATH, VAL_RAW_PARQUET_PATH, TEST_RAW_PARQUET_PATH)
    raw_valid = False
    if all(os.path.isfile(p) for p in raw_paths):
        if os.path.isfile(CLEANING_SPLIT_META_JSON_PATH):
            with open(CLEANING_SPLIT_META_JSON_PATH, "r", encoding="utf-8") as handle:
                meta = json.load(handle)
            raw_valid = meta.get("pipeline_version") == SPLIT_META_VERSION
        elif os.path.isfile(RAW_PARQUET_PATH):
            raw_valid = (
                sum(int(pq.read_metadata(p).num_rows) for p in raw_paths)
                == int(pq.read_metadata(RAW_PARQUET_PATH).num_rows)
            )

    if not raw_valid:
        prepare_or_load_raw_splits(
            raw_parquet_path=RAW_PARQUET_PATH,
            audit_json_path=AUDIT_SUMMARY_JSON_PATH,
            meta_json_path=CLEANING_SPLIT_META_JSON_PATH,
            train_path=TRAIN_RAW_PARQUET_PATH,
            val_path=VAL_RAW_PARQUET_PATH,
            test_path=TEST_RAW_PARQUET_PATH,
            seed=SEED,
        )

    expected_rows = [int(pq.read_metadata(p).num_rows) for p in raw_paths]
    derived_groups = (
        (TRAIN_ENG_PARQUET_PATH, VAL_ENG_PARQUET_PATH, TEST_ENG_PARQUET_PATH),
        (TRAIN_SCALED_PARQUET_PATH, VAL_SCALED_PARQUET_PATH, TEST_SCALED_PARQUET_PATH),
        (TRAIN_PCA95_PARQUET_PATH, VAL_PCA95_PARQUET_PATH, TEST_PCA95_PARQUET_PATH),
    )
    joblib_paths = (
        FEATURE_ENGINEER_JOBLIB_PATH,
        ROBUST_SCALER_JOBLIB_PATH,
        PCA95_JOBLIB_PATH,
    )

    derived_valid = all(os.path.isfile(p) for p in joblib_paths)
    if derived_valid:
        for group in derived_groups:
            for path, exp_n in zip(group, expected_rows):
                if not os.path.isfile(path) or int(pq.read_metadata(path).num_rows) != exp_n:
                    derived_valid = False
                    break
            if not derived_valid:
                break

    if not derived_valid:
        redundant_cols = list(DEFAULT_REDUNDANT_DROP_COLS)
        if os.path.isfile(PREPROCESS_SUMMARY_JSON_PATH):
            with open(PREPROCESS_SUMMARY_JSON_PATH, "r", encoding="utf-8") as handle:
                prep_summary = json.load(handle)
            saved_cols = prep_summary.get("redundant_drop_cols")
            if isinstance(saved_cols, list) and len(saved_cols) > 0:
                redundant_cols = [str(c) for c in saved_cols]
        fit_and_export_representations(
            train_raw_path=TRAIN_RAW_PARQUET_PATH,
            val_raw_path=VAL_RAW_PARQUET_PATH,
            test_raw_path=TEST_RAW_PARQUET_PATH,
            redundant_drop_cols=redundant_cols,
            summary_json_path=PREPROCESS_SUMMARY_JSON_PATH,
            target_col="Attack",
            seed=SEED,
        )

    total_rows = float(sum(expected_rows))
    rows = []
    for idx, split_name in enumerate(("Train", "Validation", "Test")):
        rows.append(
            {
                "Split": split_name,
                "Rows": expected_rows[idx],
                "Share_Pct": round((expected_rows[idx] / total_rows) * 100.0, 2),
                "Engineered_Features": int(pq.read_metadata(derived_groups[0][idx]).num_columns) - 1,
                "Scaled_Features": int(pq.read_metadata(derived_groups[1][idx]).num_columns) - 1,
                "PCA95_Components": int(pq.read_metadata(derived_groups[2][idx]).num_columns) - 1,
            }
        )
    return pd.DataFrame(rows)


def compute_class_weights_table(
    train_parquet_path: str = TRAIN_ENG_PARQUET_PATH,
    target_col: str = "Attack",
) -> tuple[pd.DataFrame, list[str], dict[int, float]]:
    y_series = pd.read_parquet(train_parquet_path, columns=[target_col], engine="pyarrow")[target_col]
    y_str = y_series.astype(str)
    vc = y_str.value_counts(dropna=False)
    class_names = sorted(vc.index.astype(str).tolist())
    n_total = float(len(y_str))
    n_classes = float(len(class_names))
    class_weight_dict: dict[int, float] = {}
    table_rows = []
    for idx, cls_name in enumerate(class_names):
        cnt = int(vc.loc[cls_name])
        weight = n_total / (n_classes * float(cnt))
        class_weight_dict[idx] = float(weight)
        table_rows.append(
            {
                "Class_Index": idx,
                "Attack": cls_name,
                "Train_Count": cnt,
                "Train_Pct": round((cnt / n_total) * 100.0, 4),
                "Inverse_Freq_Weight": round(weight, 4),
            }
        )
    weights_df = (
        pd.DataFrame(table_rows)
        .sort_values("Train_Count", ascending=False)
        .reset_index(drop=True)
    )
    return weights_df, class_names, class_weight_dict


def _load_xy(
    parquet_path: str,
    class_to_idx: dict[str, int],
    target_col: str = "Attack",
) -> tuple[np.ndarray, np.ndarray]:
    assert parquet_path not in TEST_PARQUET_PATHS
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    y = df[target_col].astype(str).map(class_to_idx).to_numpy(dtype=np.int32)
    X = df.drop(columns=[target_col]).to_numpy(dtype=np.float32, copy=True)
    del df
    gc.collect()
    return X, y


def _make_estimator(
    family: str,
    params: dict,
    class_weight_dict: dict[int, float],
    use_gpu: bool,
    seed: int = SEED,
):
    n_classes = len(class_weight_dict)
    if family == "LogisticRegression":
        return LogisticRegression(
            solver="lbfgs",
            max_iter=100,
            tol=1e-3,
            class_weight=class_weight_dict,
            random_state=seed,
            **params,
        )
    if family == "RandomForest":
        return RandomForestClassifier(
            n_estimators=100,
            max_features="sqrt",
            bootstrap=True,
            max_samples=500_000,
            class_weight=class_weight_dict,
            n_jobs=-1,
            random_state=seed,
            **params,
        )
    if family == "ExtraTrees":
        return ExtraTreesClassifier(
            n_estimators=100,
            max_features="sqrt",
            bootstrap=True,
            max_samples=500_000,
            class_weight=class_weight_dict,
            n_jobs=-1,
            random_state=seed,
            **params,
        )
    if family == "XGBoost":
        return XGBClassifier(
            n_estimators=120,
            learning_rate=0.12,
            tree_method="hist",
            device="cuda" if use_gpu else "cpu",
            objective="multi:softprob",
            eval_metric="mlogloss",
            subsample=0.8,
            colsample_bytree=0.8,
            max_delta_step=1,
            reg_lambda=2.0,
            verbosity=0,
            n_jobs=-1,
            random_state=seed,
            **params,
        )
    if family == "LightGBM":
        return LGBMClassifier(
            n_estimators=120,
            max_depth=10,
            learning_rate=0.08,
            objective="multiclass",
            num_class=n_classes,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            class_weight=class_weight_dict,
            force_col_wise=True,
            n_jobs=-1,
            verbose=-1,
            random_state=seed,
            **params,
        )
    if family == "CatBoost" and CatBoostClassifier is not None:
        return CatBoostClassifier(
            iterations=200,
            l2_leaf_reg=5.0,
            loss_function="MultiClass",
            task_type="GPU" if use_gpu else "CPU",
            class_weights=[class_weight_dict[i] for i in range(n_classes)],
            allow_writing_files=False,
            verbose=0,
            random_seed=seed,
            **params,
        )
    if family == "HistGradientBoosting":
        return HistGradientBoostingClassifier(
            max_iter=120,
            learning_rate=0.1,
            l2_regularization=5.0,
            class_weight=class_weight_dict,
            random_state=seed,
            **params,
        )
    raise ValueError(f"Unsupported model family: {family}")


def _tune_variant(
    variant_name: str,
    slug: str,
    family: str,
    representation: str,
    param_grid: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_weight_dict: dict[int, float],
    sample_weight_train: np.ndarray,
    use_gpu: bool,
    seed: int = SEED,
) -> tuple[list[dict], dict, dict]:
    grid_rows = []
    best_score = -1.0
    best_row: dict = {}
    best_params: dict = {}
    best_est = None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for params in ParameterGrid(param_grid):
            est = _make_estimator(family, params, class_weight_dict, use_gpu=use_gpu, seed=seed)
            t0 = time.perf_counter()
            if family == "XGBoost":
                est.fit(X_train, y_train, sample_weight=sample_weight_train)
            else:
                est.fit(X_train, y_train)
            fit_sec = time.perf_counter() - t0
            y_pred = np.asarray(est.predict(X_val)).reshape(-1).astype(np.int32)
            macro_f1 = float(f1_score(y_val, y_pred, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_val, y_pred, average="weighted", zero_division=0))
            acc = float(accuracy_score(y_val, y_pred))
            row = {
                "Model": variant_name,
                "Family": family,
                "Representation": representation,
                "Params_JSON": json.dumps(params, sort_keys=True),
                "Train_Time_Sec": round(fit_sec, 3),
                "Val_Macro_F1": round(macro_f1, 6),
                "Val_Weighted_F1": round(weighted_f1, 6),
                "Val_Accuracy": round(acc, 6),
            }
            grid_rows.append(row)
            if macro_f1 > best_score:
                best_score = macro_f1
                best_est = est
                best_params = dict(params)
                best_row = dict(row)
            else:
                del est
            del y_pred
            gc.collect()

    model_path = os.path.join(ARTIFACTS_DIR, f"best_{slug}.joblib")
    save_joblib_artifact(best_est, model_path)
    best_row["Artifact_File"] = os.path.basename(model_path)
    best_row["Artifact_Path"] = model_path
    best_row["Model_Size_MB"] = round(os.path.getsize(model_path) / (1024 ** 2), 4)
    del best_est
    gc.collect()
    return grid_rows, best_row, best_params


def run_model_tuning(use_gpu: bool = True, seed: int = SEED) -> dict:
    configure_pandas_and_seeds(seed)
    splits_df = ensure_prepared_splits()
    weights_df, class_names, class_weight_dict = compute_class_weights_table()
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}
    weights_arr = np.array([class_weight_dict[i] for i in range(len(class_names))], dtype=np.float32)

    all_grid_rows: list[dict] = []
    best_rows: list[dict] = []
    best_params_by_model: dict[str, dict] = {}

    X_train, y_train = _load_xy(TRAIN_SCALED_PARQUET_PATH, class_to_idx)
    X_val, y_val = _load_xy(VAL_SCALED_PARQUET_PATH, class_to_idx)
    sample_weight_train = weights_arr[y_train]
    g_rows, b_row, b_params = _tune_variant(
        "LogisticRegression_Scaled",
        "logreg_scaled",
        "LogisticRegression",
        "scaled",
        {"C": [0.1, 1.0, 10.0]},
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight_dict,
        sample_weight_train,
        use_gpu=use_gpu,
        seed=seed,
    )
    all_grid_rows.extend(g_rows)
    best_rows.append(b_row)
    best_params_by_model[b_row["Model"]] = b_params
    logreg_full_row = b_row
    del X_train, y_train, X_val, y_val, sample_weight_train
    gc.collect()

    boost_spec = (
        ("CatBoost", "catboost", "CatBoost", {"depth": [6, 8], "learning_rate": [0.1, 0.2]})
        if CatBoostClassifier is not None
        else (
            "HistGradientBoosting",
            "hist_gbdt",
            "HistGradientBoosting",
            {"max_depth": [6, 10], "min_samples_leaf": [50, 200]},
        )
    )
    tree_specs = [
        ("RandomForest", "random_forest", "RandomForest", {"max_depth": [12, 18], "min_samples_leaf": [5, 20]}),
        ("ExtraTrees", "extra_trees", "ExtraTrees", {"max_depth": [12, 18], "min_samples_leaf": [5, 20]}),
        ("XGBoost", "xgboost", "XGBoost", {"max_depth": [6, 10], "min_child_weight": [5, 20]}),
        ("LightGBM", "lightgbm", "LightGBM", {"num_leaves": [31, 63], "min_child_samples": [50, 200]}),
        boost_spec,
    ]

    X_train, y_train = _load_xy(TRAIN_ENG_PARQUET_PATH, class_to_idx)
    X_val, y_val = _load_xy(VAL_ENG_PARQUET_PATH, class_to_idx)
    sample_weight_train = weights_arr[y_train]
    tree_best_rows = []
    for name, slug, family, grid in tree_specs:
        g_rows, b_row, b_params = _tune_variant(
            name,
            slug,
            family,
            "engineered",
            grid,
            X_train,
            y_train,
            X_val,
            y_val,
            class_weight_dict,
            sample_weight_train,
            use_gpu=use_gpu,
            seed=seed,
        )
        all_grid_rows.extend(g_rows)
        best_rows.append(b_row)
        tree_best_rows.append(b_row)
        best_params_by_model[b_row["Model"]] = b_params
    del X_train, y_train, X_val, y_val, sample_weight_train
    gc.collect()

    best_tree_row = max(tree_best_rows, key=lambda r: float(r["Val_Macro_F1"]))
    best_tree_family = str(best_tree_row["Family"])
    best_tree_grid = {k: [v] for k, v in best_params_by_model[best_tree_row["Model"]].items()}

    X_train, y_train = _load_xy(TRAIN_PCA95_PARQUET_PATH, class_to_idx)
    X_val, y_val = _load_xy(VAL_PCA95_PARQUET_PATH, class_to_idx)
    sample_weight_train = weights_arr[y_train]
    g_rows, logreg_pca_row, b_params = _tune_variant(
        "LogisticRegression_PCA95",
        "logreg_pca95",
        "LogisticRegression",
        "pca95",
        {"C": [0.1, 1.0, 10.0]},
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight_dict,
        sample_weight_train,
        use_gpu=use_gpu,
        seed=seed,
    )
    all_grid_rows.extend(g_rows)
    best_rows.append(logreg_pca_row)
    best_params_by_model[logreg_pca_row["Model"]] = b_params

    g_rows, tree_pca_row, b_params = _tune_variant(
        f"{best_tree_family}_PCA95",
        "tree_pca95",
        best_tree_family,
        "pca95",
        best_tree_grid,
        X_train,
        y_train,
        X_val,
        y_val,
        class_weight_dict,
        sample_weight_train,
        use_gpu=use_gpu,
        seed=seed,
    )
    all_grid_rows.extend(g_rows)
    best_rows.append(tree_pca_row)
    best_params_by_model[tree_pca_row["Model"]] = b_params
    del X_train, y_train, X_val, y_val, sample_weight_train
    gc.collect()

    grid_df = pd.DataFrame(all_grid_rows)
    best_df = (
        pd.DataFrame(best_rows)
        .sort_values("Val_Macro_F1", ascending=False)
        .reset_index(drop=True)
    )
    pca_ablation_df = pd.DataFrame(
        [
            {
                "Family": "LogisticRegression",
                "Full_Model": logreg_full_row["Model"],
                "Full_Val_Macro_F1": logreg_full_row["Val_Macro_F1"],
                "Full_Train_Time_Sec": logreg_full_row["Train_Time_Sec"],
                "PCA95_Model": logreg_pca_row["Model"],
                "PCA95_Val_Macro_F1": logreg_pca_row["Val_Macro_F1"],
                "PCA95_Train_Time_Sec": logreg_pca_row["Train_Time_Sec"],
                "Macro_F1_Delta_PCA_Minus_Full": round(
                    float(logreg_pca_row["Val_Macro_F1"]) - float(logreg_full_row["Val_Macro_F1"]),
                    6,
                ),
            },
            {
                "Family": best_tree_family,
                "Full_Model": best_tree_row["Model"],
                "Full_Val_Macro_F1": best_tree_row["Val_Macro_F1"],
                "Full_Train_Time_Sec": best_tree_row["Train_Time_Sec"],
                "PCA95_Model": tree_pca_row["Model"],
                "PCA95_Val_Macro_F1": tree_pca_row["Val_Macro_F1"],
                "PCA95_Train_Time_Sec": tree_pca_row["Train_Time_Sec"],
                "Macro_F1_Delta_PCA_Minus_Full": round(
                    float(tree_pca_row["Val_Macro_F1"]) - float(best_tree_row["Val_Macro_F1"]),
                    6,
                ),
            },
        ]
    )

    save_parquet_artifact(grid_df, GRID_RESULTS_PARQUET_PATH)
    save_parquet_artifact(best_df, BEST_MODELS_PARQUET_PATH)
    save_json_artifact(
        {
            "seed": int(seed),
            "use_gpu": bool(use_gpu),
            "catboost_available": bool(CatBoostClassifier is not None),
            "class_names": class_names,
            "class_weights": class_weight_dict,
            "best_tree_family": best_tree_family,
            "splits": splits_df.to_dict(orient="records"),
            "best_models": best_df.to_dict(orient="records"),
            "pca_ablation": pca_ablation_df.to_dict(orient="records"),
        },
        TUNING_SUMMARY_JSON_PATH,
    )
    return {
        "grid_df": grid_df,
        "best_df": best_df,
        "pca_ablation_df": pca_ablation_df,
    }
