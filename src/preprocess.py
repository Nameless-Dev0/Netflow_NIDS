import gc
import json
import os
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import chi2 as scipy_chi2
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.data_io import (
    FEATURE_ENGINEER_JOBLIB_PATH,
    PCA95_JOBLIB_PATH,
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
    save_joblib_artifact,
    save_json_artifact,
    save_parquet_artifact,
)

DROPPED_TARGET_COL = "Label"
PHASE2_META_VERSION = "phase2_v2_raw45_dedup"

DROPPED_FEATURE_COLS = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
    "FLOW_DURATION_MILLISECONDS",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
]

DISCRETE_PROTOCOL_COLS = [
    "PROTOCOL",
    "L7_PROTO",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DNS_QUERY_TYPE",
    "FTP_COMMAND_RET_CODE",
]

PROTECTED_RATIO_PRIMITIVES = [
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "DURATION_IN",
    "DURATION_OUT",
]

PACKET_LEN_WINDOW_COLS = {
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
}

ENGINEERED_BOUNDED_RATIOS = [
    "BYTE_RATIO_IN",
    "PKT_RATIO_IN",
    "FLOW_DURATION_SYMMETRY",
]

ENGINEERED_UNBOUNDED_RATIOS = [
    "MEAN_PKT_SIZE_IN",
    "MEAN_PKT_SIZE_OUT",
]


def _signed_log1p(arr: np.ndarray) -> np.ndarray:
    arr64 = np.asarray(arr, dtype=np.float64)
    return np.sign(arr64) * np.log1p(np.abs(arr64))


def _load_phase1_lookup(phase1_json_path: str) -> dict:
    if not phase1_json_path or not os.path.isfile(phase1_json_path):
        return {}
    with open(phase1_json_path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def _build_dropped_columns_table(raw_df: pd.DataFrame, phase1_data: dict) -> pd.DataFrame:
    leak_map = {
        row["Feature"]: row
        for row in phase1_data.get("leakage_summary", [])
        if "Feature" in row
    }
    dns_map = {
        row["Feature"]: row
        for row in phase1_data.get("dns_ftp_sparsity", [])
        if "Feature" in row
    }
    icmp_rows = phase1_data.get("icmp_artifacts", [])
    non_icmp_row = next(
        (row for row in icmp_rows if row.get("Protocol_Group") == "All_Non_ICMP_Protocol_Ne_1"),
        {},
    )
    ttl_eq_pct = phase1_data.get("min_ttl_equals_max_ttl_pct")
    if ttl_eq_pct is None and "MIN_TTL" in raw_df.columns and "MAX_TTL" in raw_df.columns:
        ttl_eq_pct = round(
            float((raw_df["MIN_TTL"].to_numpy() == raw_df["MAX_TTL"].to_numpy()).mean() * 100.0),
            4,
        )

    total_n = float(len(raw_df))
    s2d_arr = raw_df["SRC_TO_DST_SECOND_BYTES"].to_numpy(dtype=np.float64, copy=False)
    d2s_arr = raw_df["DST_TO_SRC_SECOND_BYTES"].to_numpy(dtype=np.float64, copy=False)
    in_b_arr = raw_df["IN_BYTES"].to_numpy(dtype=np.float64, copy=False)
    out_b_arr = raw_df["OUT_BYTES"].to_numpy(dtype=np.float64, copy=False)
    dur_ms_arr = raw_df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64, copy=False)
    proto_arr = raw_df["PROTOCOL"].to_numpy(copy=False)
    icmp_t_arr = raw_df["ICMP_TYPE"].to_numpy(dtype=np.float64, copy=False)
    icmp_v4_arr = raw_df["ICMP_IPV4_TYPE"].to_numpy(dtype=np.float64, copy=False)

    s2d_over_f32 = int((s2d_arr > 3.4e38).sum())
    s2d_over_in = int((s2d_arr > in_b_arr).sum())
    d2s_over_f32 = int((d2s_arr > 3.4e38).sum())
    d2s_over_out = int((d2s_arr > out_b_arr).sum())
    wrap_cnt = int((dur_ms_arr >= 4_294_000.0).sum())
    nonzero_dur_cnt = int((dur_ms_arr > 0).sum())
    wrap_pct_all = round((wrap_cnt / total_n) * 100.0, 4) if total_n > 0 else 0.0
    wrap_pct_nz = round((wrap_cnt / float(nonzero_dur_cnt)) * 100.0, 2) if nonzero_dur_cnt > 0 else 0.0
    zero_dur_pct = round(((total_n - nonzero_dur_cnt) / total_n) * 100.0, 2) if total_n > 0 else 0.0

    non_icmp_t_nz = int(((proto_arr != 1) & (icmp_t_arr != 0)).sum())
    all_t_nz = int((icmp_t_arr != 0).sum())
    non_icmp_t_share = round((non_icmp_t_nz / float(all_t_nz)) * 100.0, 2) if all_t_nz > 0 else 0.0
    non_icmp_v4_nz = int(((proto_arr != 1) & (icmp_v4_arr != 0)).sum())
    all_v4_nz = int((icmp_v4_arr != 0).sum())
    non_icmp_v4_share = round((non_icmp_v4_nz / float(all_v4_nz)) * 100.0, 2) if all_v4_nz > 0 else 0.0
    div256_pct = float(non_icmp_row.get("Div256_Exact_Match_Pct", 100.0))

    def _leak_str(col_name: str, extra: str = "") -> str:
        info = leak_map.get(col_name, {})
        if not info:
            return f"Verified testbed leakage{extra}"
        return (
            f"Unique={info.get('Unique_Values')}, "
            f"weighted_purity={info.get('Weighted_Majority_Purity_Pct')}%, "
            f"ge95_pure_flows={info.get('Flows_In_Ge95Pct_Pure_Values_Pct')}%, "
            f"NMI={info.get('Normalized_Mutual_Info_Pct')}%{extra}"
        )

    dns_info = dns_map.get("DNS_QUERY_ID", {})
    dns_ev = (
        f"Zero={dns_info.get('Zero_Pct')}%, "
        f"unique_nz={dns_info.get('Unique_NonZero_Values')}, "
        f"entropy={dns_info.get('NonZero_Entropy_Bits')} bits"
        if dns_info
        else "Random 16-bit transaction ID noise"
    )

    rows = [
        {
            "Column": DROPPED_TARGET_COL,
            "Category": "Target_Leakage",
            "Quantitative_Evidence": "Binary target deterministically derived from Attack with 0 mismatches",
        },
        {
            "Column": "IPV4_SRC_ADDR",
            "Category": "Host_Identifier_Leakage",
            "Quantitative_Evidence": _leak_str("IPV4_SRC_ADDR"),
        },
        {
            "Column": "IPV4_DST_ADDR",
            "Category": "Host_Identifier_Leakage",
            "Quantitative_Evidence": _leak_str("IPV4_DST_ADDR"),
        },
        {
            "Column": "L4_SRC_PORT",
            "Category": "Ephemeral_Port_Leakage",
            "Quantitative_Evidence": _leak_str("L4_SRC_PORT"),
        },
        {
            "Column": "L4_DST_PORT",
            "Category": "Testbed_Service_Fingerprint",
            "Quantitative_Evidence": _leak_str("L4_DST_PORT"),
        },
        {
            "Column": "MIN_TTL",
            "Category": "Testbed_OS_Hop_Fingerprint",
            "Quantitative_Evidence": _leak_str("MIN_TTL", f", MIN_eq_MAX={ttl_eq_pct}%"),
        },
        {
            "Column": "MAX_TTL",
            "Category": "Testbed_OS_Hop_Fingerprint",
            "Quantitative_Evidence": _leak_str("MAX_TTL", f", MIN_eq_MAX={ttl_eq_pct}%"),
        },
        {
            "Column": "FLOW_DURATION_MILLISECONDS",
            "Category": "Exporter_Wraparound_Artifact",
            "Quantitative_Evidence": (
                f"Zero={zero_dur_pct}%, wrapped_ge_4294000ms={wrap_cnt:,} "
                f"({wrap_pct_all}% of all, {wrap_pct_nz}% of non-zero)"
            ),
        },
        {
            "Column": "SRC_TO_DST_SECOND_BYTES",
            "Category": "Exporter_Corrupted_Field",
            "Quantitative_Evidence": (
                f"Values_gt_3.4e38={s2d_over_f32:,}, values_gt_IN_BYTES={s2d_over_in:,}; "
                f"float64 variance overflows to inf"
            ),
        },
        {
            "Column": "DST_TO_SRC_SECOND_BYTES",
            "Category": "Exporter_Corrupted_Field",
            "Quantitative_Evidence": (
                f"Values_gt_3.4e38={d2s_over_f32:,}, values_gt_OUT_BYTES={d2s_over_out:,}; "
                f"float64 variance overflows to inf"
            ),
        },
        {
            "Column": "ICMP_TYPE",
            "Category": "Exporter_Union_Artifact",
            "Quantitative_Evidence": (
                f"Non_ICMP_nonzero={non_icmp_t_nz:,} ({non_icmp_t_share}% of all non-zero), "
                f"div256_match={div256_pct}%"
            ),
        },
        {
            "Column": "ICMP_IPV4_TYPE",
            "Category": "Exporter_Union_Artifact",
            "Quantitative_Evidence": (
                f"Non_ICMP_nonzero={non_icmp_v4_nz:,} ({non_icmp_v4_share}% of all non-zero), "
                f"div256_match={div256_pct}%"
            ),
        },
        {
            "Column": "DNS_QUERY_ID",
            "Category": "Random_Transaction_ID_Noise",
            "Quantitative_Evidence": dns_ev,
        },
    ]
    return pd.DataFrame(rows)


def _phase1_exact_dup_verified_zero(phase1_data: dict, row_count: int) -> bool:
    dup_rows = phase1_data.get("duplicate_and_conflict_summary", [])
    if not dup_rows:
        return False
    lookup = {
        row.get("Metric"): row.get("Value")
        for row in dup_rows
        if isinstance(row, dict)
    }
    p1_total = lookup.get("Total_Rows")
    p1_extra = lookup.get("Exact_Extra_Duplicate_Rows")
    if p1_total is None or p1_extra is None:
        return False
    return int(round(float(p1_total))) == int(row_count) and int(round(float(p1_extra))) == 0


def prepare_or_load_raw_splits(
    raw_parquet_path: str,
    phase1_json_path: str,
    meta_json_path: str,
    train_path: str = TRAIN_RAW_PARQUET_PATH,
    val_path: str = VAL_RAW_PARQUET_PATH,
    test_path: str = TEST_RAW_PARQUET_PATH,
    target_col: str = "Attack",
    seed: int = SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cache_valid = False
    if all(os.path.isfile(path) for path in (train_path, val_path, test_path, meta_json_path)):
        with open(meta_json_path, "r", encoding="utf-8") as handle:
            existing_meta = json.load(handle)
        cache_valid = existing_meta.get("pipeline_version") == PHASE2_META_VERSION

    if not cache_valid:
        raw_df = pd.read_parquet(raw_parquet_path, engine="pyarrow")
        phase1_data = _load_phase1_lookup(phase1_json_path)
        dropped_columns_df = _build_dropped_columns_table(raw_df, phase1_data)

        rows_before = int(len(raw_df))
        before_vc = raw_df[target_col].value_counts(dropna=False).sort_values(ascending=False)
        drop_all = [DROPPED_TARGET_COL] + list(DROPPED_FEATURE_COLS)
        kept_cols = [col for col in raw_df.columns if col not in drop_all]

        if _phase1_exact_dup_verified_zero(phase1_data, rows_before):
            dup_removed = 0
            dup_vc = pd.Series(dtype=np.int64)
            dedup_df = raw_df.loc[:, kept_cols].reset_index(drop=True)
            del raw_df
            gc.collect()
        else:
            raw_dup_mask = raw_df.duplicated(keep="first")
            dup_removed = int(raw_dup_mask.sum())
            dup_vc = raw_df.loc[raw_dup_mask, target_col].value_counts(dropna=False)
            dedup_df = raw_df.loc[~raw_dup_mask, kept_cols].reset_index(drop=True)
            del raw_df, raw_dup_mask
            gc.collect()

        rows_after = int(len(dedup_df))
        after_vc = dedup_df[target_col].value_counts(dropna=False)

        dedup_by_class_rows = []
        for cls_name, cnt_before in before_vc.items():
            nb = int(cnt_before)
            nd = int(dup_vc.get(cls_name, 0))
            na = int(after_vc.get(cls_name, 0))
            dedup_by_class_rows.append(
                {
                    "Attack": str(cls_name),
                    "Rows_Before_Dedup": nb,
                    "Raw_45Col_Duplicates_Removed": nd,
                    "Duplicate_Removed_Pct": round((nd / nb) * 100.0, 4) if nb > 0 else 0.0,
                    "Rows_After_Dedup": na,
                    "Post_Dedup_Class_Pct": round((na / rows_after) * 100.0, 4) if rows_after > 0 else 0.0,
                }
            )
        dedup_by_class_df = pd.DataFrame(dedup_by_class_rows)

        all_indices = np.arange(rows_after, dtype=np.int64)
        y_codes = dedup_df[target_col].cat.codes.to_numpy()
        train_idx, temp_idx = train_test_split(
            all_indices,
            test_size=0.40,
            stratify=y_codes,
            random_state=seed,
        )
        val_idx, test_idx = train_test_split(
            temp_idx,
            test_size=0.50,
            stratify=y_codes[temp_idx],
            random_state=seed,
        )
        train_idx.sort()
        val_idx.sort()
        test_idx.sort()
        del all_indices, temp_idx, y_codes
        gc.collect()

        overlap_tv = int(np.intersect1d(train_idx, val_idx, assume_unique=True).size)
        overlap_tt = int(np.intersect1d(train_idx, test_idx, assume_unique=True).size)
        overlap_vt = int(np.intersect1d(val_idx, test_idx, assume_unique=True).size)
        total_overlap = overlap_tv + overlap_tt + overlap_vt
        assert total_overlap == 0
        assert (len(train_idx) + len(val_idx) + len(test_idx)) == rows_after

        dedup_summary_df = pd.DataFrame(
            [
                {"Metric": "Rows_Before_Dedup", "Value": rows_before},
                {"Metric": "Raw_45Col_Exact_Duplicates_Removed", "Value": dup_removed},
                {
                    "Metric": "Raw_45Col_Duplicate_Removed_Pct",
                    "Value": round((dup_removed / rows_before) * 100.0, 4) if rows_before > 0 else 0.0,
                },
                {"Metric": "Rows_After_Dedup", "Value": rows_after},
                {"Metric": "Retained_Raw_Feature_Count", "Value": int(dedup_df.shape[1] - 1)},
                {"Metric": "Train_Rows_60Pct", "Value": int(len(train_idx))},
                {"Metric": "Val_Rows_20Pct", "Value": int(len(val_idx))},
                {"Metric": "Test_Rows_20Pct", "Value": int(len(test_idx))},
                {"Metric": "Index_Overlap_Count", "Value": total_overlap},
            ]
        )

        train_df = dedup_df.iloc[train_idx].reset_index(drop=True)
        save_parquet_artifact(train_df, train_path)
        tr_vc = train_df[target_col].value_counts(dropna=False)
        del train_df
        gc.collect()

        val_df = dedup_df.iloc[val_idx].reset_index(drop=True)
        save_parquet_artifact(val_df, val_path)
        va_vc = val_df[target_col].value_counts(dropna=False)
        del val_df
        gc.collect()

        test_df = dedup_df.iloc[test_idx].reset_index(drop=True)
        save_parquet_artifact(test_df, test_path)
        te_vc = test_df[target_col].value_counts(dropna=False)
        del test_df, dedup_df
        gc.collect()

        split_rows = []
        for cls_name in dedup_by_class_df["Attack"].tolist():
            tc = int(tr_vc.get(cls_name, 0))
            vc = int(va_vc.get(cls_name, 0))
            ec = int(te_vc.get(cls_name, 0))
            tot_c = tc + vc + ec
            split_rows.append(
                {
                    "Attack": cls_name,
                    "Train_Count": tc,
                    "Train_Pct": round((tc / len(train_idx)) * 100.0, 4) if len(train_idx) > 0 else 0.0,
                    "Val_Count": vc,
                    "Val_Pct": round((vc / len(val_idx)) * 100.0, 4) if len(val_idx) > 0 else 0.0,
                    "Test_Count": ec,
                    "Test_Pct": round((ec / len(test_idx)) * 100.0, 4) if len(test_idx) > 0 else 0.0,
                    "Total_Count": tot_c,
                }
            )
        split_rows.append(
            {
                "Attack": "TOTAL",
                "Train_Count": int(len(train_idx)),
                "Train_Pct": 100.0,
                "Val_Count": int(len(val_idx)),
                "Val_Pct": 100.0,
                "Test_Count": int(len(test_idx)),
                "Test_Pct": 100.0,
                "Total_Count": rows_after,
            }
        )
        split_summary_df = pd.DataFrame(split_rows)

        meta_payload = {
            "pipeline_version": PHASE2_META_VERSION,
            "seed": int(seed),
            "dropped_columns": dropped_columns_df.to_dict(orient="records"),
            "dedup_summary": dedup_summary_df.to_dict(orient="records"),
            "dedup_by_class": dedup_by_class_df.to_dict(orient="records"),
            "split_summary": split_summary_df.to_dict(orient="records"),
        }
        save_json_artifact(meta_payload, meta_json_path)

    with open(meta_json_path, "r", encoding="utf-8") as handle:
        loaded_meta = json.load(handle)

    train_raw_df = pd.read_parquet(train_path, engine="pyarrow")
    dropped_columns_df = pd.DataFrame(loaded_meta["dropped_columns"])
    dedup_summary_df = pd.DataFrame(loaded_meta["dedup_summary"])
    dedup_by_class_df = pd.DataFrame(loaded_meta["dedup_by_class"])
    split_summary_df = pd.DataFrame(loaded_meta["split_summary"])
    return train_raw_df, dropped_columns_df, dedup_summary_df, dedup_by_class_df, split_summary_df


def compute_train_relationships(
    train_df: pd.DataFrame,
    target_col: str = "Attack",
    sample_size: int = 150_000,
    collinear_threshold: float = 0.85,
    prune_threshold: float = 0.95,
    seed: int = SEED,
) -> dict:
    feature_cols = [col for col in train_df.columns if col != target_col]
    n_train = int(len(train_df))
    y_train_codes = train_df[target_col].cat.codes.to_numpy()

    if n_train > sample_size:
        sample_idx, _ = train_test_split(
            np.arange(n_train, dtype=np.int64),
            train_size=sample_size,
            stratify=y_train_codes,
            random_state=seed,
        )
        sample_idx.sort()
        sub_df = train_df.iloc[sample_idx]
    else:
        sub_df = train_df

    full_vc = train_df[target_col].value_counts(dropna=False).sort_values(ascending=False)
    sub_vc = sub_df[target_col].value_counts(dropna=False)
    sample_meta_rows = []
    for cls_name, full_cnt in full_vc.items():
        nf = int(full_cnt)
        ns = int(sub_vc.get(cls_name, 0))
        sample_meta_rows.append(
            {
                "Attack": str(cls_name),
                "Train_Full_Count": nf,
                "Subsample_Count": ns,
                "Subsample_Share_Pct": round((ns / float(len(sub_df))) * 100.0, 4) if len(sub_df) > 0 else 0.0,
                "Coverage_Of_Class_Pct": round((ns / float(nf)) * 100.0, 2) if nf > 0 else 0.0,
                "Seed": int(seed),
            }
        )
    relationship_sample_meta_df = pd.DataFrame(sample_meta_rows)

    x_sub = sub_df.loc[:, feature_cols].astype(np.float64)
    y_sub_codes = sub_df[target_col].cat.codes.to_numpy()

    spearman_corr_df = x_sub.corr(method="spearman").fillna(0.0)
    pearson_corr_df = x_sub.corr(method="pearson").fillna(0.0)

    discrete_mask = [col in DISCRETE_PROTOCOL_COLS for col in feature_cols]
    mi_scores = mutual_info_classif(
        x_sub.to_numpy(dtype=np.float64),
        y_sub_codes,
        discrete_features=discrete_mask,
        random_state=seed,
        n_jobs=-1,
    )
    mi_df = (
        pd.DataFrame(
            {
                "Feature": feature_cols,
                "Mutual_Information": np.round(mi_scores, 6),
                "Is_Discrete": discrete_mask,
            }
        )
        .sort_values("Mutual_Information", ascending=False)
        .reset_index(drop=True)
    )
    mi_lookup = dict(zip(mi_df["Feature"], mi_df["Mutual_Information"]))

    del x_sub, sub_df
    gc.collect()

    obs_df = train_df.groupby(target_col, observed=True)[feature_cols].sum()
    class_counts = (
        train_df[target_col]
        .value_counts(dropna=False)
        .reindex(obs_df.index)
        .fillna(0)
        .to_numpy(dtype=np.float64)
    )
    observed = obs_df.to_numpy(dtype=np.float64)
    col_sums = observed.sum(axis=0)
    class_probs = class_counts / float(n_train) if n_train > 0 else np.zeros_like(class_counts)
    expected = np.outer(class_probs, col_sums)

    chi2_raw = np.zeros(len(feature_cols), dtype=np.float64)
    chi2_minmax = np.zeros(len(feature_cols), dtype=np.float64)
    p_vals = np.ones(len(feature_cols), dtype=np.float64)
    dof = max(int(len(obs_df.index) - 1), 1)

    for j, col in enumerate(feature_cols):
        obs_col = observed[:, j]
        exp_col = expected[:, j]
        col_max = float(train_df[col].max())
        if col_sums[j] <= 0.0 or col_max <= 0.0:
            continue
        valid = exp_col > 0.0
        stat_raw = float(np.sum(((obs_col[valid] - exp_col[valid]) ** 2) / exp_col[valid]))
        chi2_raw[j] = stat_raw
        chi2_minmax[j] = stat_raw / col_max
        p_vals[j] = float(scipy_chi2.sf(stat_raw, df=dof))

    chi2_df = (
        pd.DataFrame(
            {
                "Feature": feature_cols,
                "Chi2_Statistic": np.round(chi2_raw, 2),
                "Log10_Chi2": np.round(np.log10(np.maximum(chi2_raw, 1.0)), 4),
                "Normalized_0_1_Chi2": np.round(chi2_minmax, 2),
                "P_Value": p_vals,
            }
        )
        .sort_values("Chi2_Statistic", ascending=False)
        .reset_index(drop=True)
    )

    collinear_rows = []
    redundant_drop_set: set[str] = set()
    schema_pos = {col: idx for idx, col in enumerate(feature_cols)}

    for i in range(len(feature_cols)):
        for j in range(i + 1, len(feature_cols)):
            col_a = feature_cols[i]
            col_b = feature_cols[j]
            p_r = float(pearson_corr_df.loc[col_a, col_b])
            s_r = float(spearman_corr_df.loc[col_a, col_b])
            if abs(p_r) >= collinear_threshold or abs(s_r) >= collinear_threshold:
                collinear_rows.append(
                    {
                        "Feature_A": col_a,
                        "Feature_B": col_b,
                        "Pearson_r": round(p_r, 4),
                        "Spearman_rho": round(s_r, 4),
                        "MI_A": round(float(mi_lookup.get(col_a, 0.0)), 6),
                        "MI_B": round(float(mi_lookup.get(col_b, 0.0)), 6),
                        "Max_Abs_Corr": round(max(abs(p_r), abs(s_r)), 4),
                    }
                )

    collinear_pairs_df = pd.DataFrame(collinear_rows)
    if not collinear_pairs_df.empty:
        collinear_pairs_df = collinear_pairs_df.sort_values(
            "Max_Abs_Corr", ascending=False
        ).reset_index(drop=True)
        resolutions = []
        for row in collinear_pairs_df.itertuples(index=False):
            col_a = row.Feature_A
            col_b = row.Feature_B
            near_dup = (abs(row.Pearson_r) >= prune_threshold) and (
                abs(row.Spearman_rho) >= prune_threshold
            )
            if near_dup and (col_a not in redundant_drop_set) and (col_b not in redundant_drop_set):
                a_prot = col_a in PROTECTED_RATIO_PRIMITIVES
                b_prot = col_b in PROTECTED_RATIO_PRIMITIVES
                if a_prot and b_prot:
                    resolutions.append("Retain_Both_Protected_Primitives")
                elif a_prot:
                    redundant_drop_set.add(col_b)
                    resolutions.append(f"Drop_{col_b}_Keep_Protected_{col_a}")
                elif b_prot:
                    redundant_drop_set.add(col_a)
                    resolutions.append(f"Drop_{col_a}_Keep_Protected_{col_b}")
                else:
                    if row.MI_A > row.MI_B:
                        drop_col = col_b
                        keep_col = col_a
                    elif row.MI_B > row.MI_A:
                        drop_col = col_a
                        keep_col = col_b
                    elif schema_pos[col_a] <= schema_pos[col_b]:
                        drop_col = col_b
                        keep_col = col_a
                    else:
                        drop_col = col_a
                        keep_col = col_b
                    redundant_drop_set.add(drop_col)
                    resolutions.append(f"Drop_{drop_col}_Keep_{keep_col}")
            elif near_dup:
                resolutions.append("Already_Resolved_Via_Prior_Pair")
            else:
                resolutions.append("Retain_For_Ratios_And_Trees_Orthogonalize_In_PCA")
        collinear_pairs_df["Resolution"] = resolutions
        collinear_pairs_df = collinear_pairs_df.drop(columns=["Max_Abs_Corr"])
    else:
        collinear_pairs_df = pd.DataFrame(
            columns=[
                "Feature_A",
                "Feature_B",
                "Pearson_r",
                "Spearman_rho",
                "MI_A",
                "MI_B",
                "Resolution",
            ]
        )

    redundant_drop_cols = [col for col in feature_cols if col in redundant_drop_set]
    return {
        "relationship_sample_meta_df": relationship_sample_meta_df,
        "spearman_corr_df": spearman_corr_df,
        "pearson_corr_df": pearson_corr_df,
        "mi_df": mi_df,
        "chi2_df": chi2_df,
        "collinear_pairs_df": collinear_pairs_df,
        "redundant_drop_cols": redundant_drop_cols,
    }


def _compute_ratio_features(clipped_data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    zeros = np.zeros_like(next(iter(clipped_data.values())), dtype=np.float64)
    in_b = clipped_data.get("IN_BYTES", zeros).astype(np.float64, copy=False)
    out_b = clipped_data.get("OUT_BYTES", zeros).astype(np.float64, copy=False)
    in_p = clipped_data.get("IN_PKTS", zeros).astype(np.float64, copy=False)
    out_p = clipped_data.get("OUT_PKTS", zeros).astype(np.float64, copy=False)
    dur_in = clipped_data.get("DURATION_IN", zeros).astype(np.float64, copy=False)
    dur_out = clipped_data.get("DURATION_OUT", zeros).astype(np.float64, copy=False)
    return {
        "BYTE_RATIO_IN": in_b / (in_b + out_b + 1.0),
        "PKT_RATIO_IN": in_p / (in_p + out_p + 1.0),
        "MEAN_PKT_SIZE_IN": in_b / np.maximum(in_p, 1.0),
        "MEAN_PKT_SIZE_OUT": out_b / np.maximum(out_p, 1.0),
        "FLOW_DURATION_SYMMETRY": (dur_in - dur_out) / (dur_in + dur_out + 1.0),
    }


class NetFlowFeatureEngineer(BaseEstimator, TransformerMixin):
    def __init__(
        self,
        drop_cols: tuple[str, ...] = (),
        clip_quantiles: tuple[float, float] = (0.0, 0.999),
        skew_threshold: float = 1.0,
    ):
        self.drop_cols = drop_cols
        self.clip_quantiles = clip_quantiles
        self.skew_threshold = skew_threshold

    def fit(self, X: pd.DataFrame, y=None):
        drop_set = set(self.drop_cols)
        self.kept_input_cols_ = [col for col in X.columns if col not in drop_set]
        self.clip_bounds_: dict[str, tuple[float, float]] = {}

        clipped_data: dict[str, np.ndarray] = {}
        for col in self.kept_input_cols_:
            arr = X[col].to_numpy(dtype=np.float64, copy=False)
            if col not in DISCRETE_PROTOCOL_COLS:
                c_min = float(arr.min()) if arr.size > 0 else 0.0
                c_max = float(arr.max()) if arr.size > 0 else 0.0
                low_b = 0.0 if c_min >= 0.0 else float(np.quantile(arr, 0.001))
                high_b = float(np.quantile(arr, self.clip_quantiles[1]))
                if high_b <= 0.0 and c_max > 0.0:
                    nz_vals = arr[arr > 0.0]
                    high_b = float(np.quantile(nz_vals, 0.995)) if nz_vals.size > 0 else c_max
                    if high_b <= 0.0:
                        high_b = c_max
                if col in PACKET_LEN_WINDOW_COLS:
                    high_b = min(high_b, 65535.0)
                if high_b < low_b:
                    high_b = low_b
                self.clip_bounds_[col] = (low_b, high_b)
                clipped_data[col] = np.clip(arr, low_b, high_b)
            else:
                clipped_data[col] = arr

        ratio_data = _compute_ratio_features(clipped_data)
        all_data = dict(clipped_data)
        all_data.update(ratio_data)

        self.feature_names_out_ = list(self.kept_input_cols_) + list(ratio_data.keys())
        self.log_cols_: list[str] = []
        skew_rows = []
        candidate_log_set = (
            set(col for col in self.kept_input_cols_ if col not in DISCRETE_PROTOCOL_COLS)
            | set(ENGINEERED_UNBOUNDED_RATIOS)
        )

        for col in self.feature_names_out_:
            vals = all_data[col]
            if col in candidate_log_set:
                skew_before = float(pd.Series(vals).skew())
                if not np.isfinite(skew_before):
                    skew_before = 0.0
                apply_log = abs(skew_before) > self.skew_threshold
                if apply_log:
                    self.log_cols_.append(col)
                    skew_after = float(pd.Series(_signed_log1p(vals)).skew())
                    if not np.isfinite(skew_after):
                        skew_after = 0.0
                else:
                    skew_after = skew_before
                clip_upper = self.clip_bounds_[col][1] if col in self.clip_bounds_ else None
                skew_rows.append(
                    {
                        "Feature": col,
                        "Clip_Upper_Train": round(clip_upper, 4) if clip_upper is not None else None,
                        "Skew_Before_Log1p": round(skew_before, 4),
                        "Skew_After_Log1p": round(skew_after, 4),
                        "Log1p_Applied": bool(apply_log),
                    }
                )

        self.skewness_report_ = skew_rows
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        log_set = set(self.log_cols_)
        prim_set = set(PROTECTED_RATIO_PRIMITIVES)
        prim_data: dict[str, np.ndarray] = {}
        out_cols: dict[str, np.ndarray] = {}

        for col in self.kept_input_cols_:
            arr = X[col].to_numpy(dtype=np.float64, copy=False)
            if col in self.clip_bounds_:
                low_b, high_b = self.clip_bounds_[col]
                clipped = np.clip(arr, low_b, high_b)
            else:
                clipped = arr
            if col in prim_set:
                prim_data[col] = clipped
            if col in log_set:
                out_cols[col] = _signed_log1p(clipped).astype(np.float32, copy=False)
            else:
                out_cols[col] = clipped.astype(np.float32, copy=False)

        ratio_data = _compute_ratio_features(prim_data)
        del prim_data
        for col, vals in ratio_data.items():
            if col in log_set:
                out_cols[col] = _signed_log1p(vals).astype(np.float32, copy=False)
            else:
                out_cols[col] = vals.astype(np.float32, copy=False)
        del ratio_data
        ordered_cols = {col: out_cols[col] for col in self.feature_names_out_}
        return pd.DataFrame(ordered_cols, index=X.index)


class PandasRobustScaler(BaseEstimator, TransformerMixin):
    def __init__(self, quantile_range: tuple[float, float] = (25.0, 75.0)):
        self.quantile_range = quantile_range

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_out_ = list(X.columns)
        self.scaler_ = RobustScaler(quantile_range=self.quantile_range)
        self.scaler_.fit(X.to_numpy(dtype=np.float32, copy=False))

        q_low_pct, q_high_pct = self.quantile_range
        effective_scale = self.scaler_.scale_.astype(np.float64, copy=True)
        adjusted_cols = []
        for idx, col in enumerate(self.feature_names_out_):
            col_vals = X[col].to_numpy(dtype=np.float64, copy=False)
            q_low = float(np.quantile(col_vals, q_low_pct / 100.0))
            q_high = float(np.quantile(col_vals, q_high_pct / 100.0))
            if (q_high - q_low) == 0.0:
                col_std = float(np.std(col_vals))
                if col_std > 1.0:
                    effective_scale[idx] = col_std
                    adjusted_cols.append(col)

        self.zero_iqr_adjusted_cols_ = adjusted_cols
        self.center_f32_ = self.scaler_.center_.astype(np.float32)
        self.scale_f32_ = np.where(effective_scale == 0.0, 1.0, effective_scale).astype(np.float32)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = X.loc[:, self.feature_names_out_].to_numpy(dtype=np.float32, copy=False)
        scaled = ((arr - self.center_f32_) / self.scale_f32_).astype(np.float32, copy=False)
        return pd.DataFrame(scaled, columns=self.feature_names_out_, index=X.index)


class PandasPCA(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=0.95, random_state: int = SEED):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_list_ = list(X.columns)
        self.pca_ = PCA(
            n_components=self.n_components,
            svd_solver="auto",
            random_state=self.random_state,
        )
        self.pca_.fit(X.to_numpy(dtype=np.float32, copy=False))
        self.feature_names_out_ = [f"PC{i + 1}" for i in range(int(self.pca_.n_components_))]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        arr = X.loc[:, self.feature_names_in_list_].to_numpy(dtype=np.float32, copy=False)
        proj = self.pca_.transform(arr).astype(np.float32, copy=False)
        return pd.DataFrame(proj, columns=self.feature_names_out_, index=X.index)


def _assert_finite_dataframe(df: pd.DataFrame) -> None:
    arr = df.to_numpy(copy=False)
    assert np.isfinite(arr).all()


def _sample_stratified_positions(
    y_series: pd.Series,
    max_per_class: int,
    seed: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    vc = y_series.value_counts(dropna=False).sort_values(ascending=False)
    pos_parts = []
    meta_rows = []
    for cls_name, full_cnt in vc.items():
        positions = np.flatnonzero((y_series == cls_name).to_numpy())
        n_full = int(full_cnt)
        n_take = min(n_full, max_per_class)
        if n_full > n_take:
            chosen = rng.choice(positions, size=n_take, replace=False)
            chosen.sort()
        else:
            chosen = positions
        pos_parts.append(chosen)
        meta_rows.append(
            {
                "Attack": str(cls_name),
                "Train_Full_Count": n_full,
                "Scatter_Sample_Count": int(n_take),
                "Coverage_Pct": round((n_take / float(n_full)) * 100.0, 2) if n_full > 0 else 0.0,
                "Seed": int(seed),
            }
        )
    all_chosen = np.concatenate(pos_parts)
    all_chosen.sort()
    return all_chosen, pd.DataFrame(meta_rows)


def _build_artifact_manifest() -> pd.DataFrame:
    parquet_specs = [
        ("train_raw.parquet", TRAIN_RAW_PARQUET_PATH),
        ("val_raw.parquet", VAL_RAW_PARQUET_PATH),
        ("test_raw.parquet", TEST_RAW_PARQUET_PATH),
        ("train_engineered.parquet", TRAIN_ENG_PARQUET_PATH),
        ("val_engineered.parquet", VAL_ENG_PARQUET_PATH),
        ("test_engineered.parquet", TEST_ENG_PARQUET_PATH),
        ("train_scaled.parquet", TRAIN_SCALED_PARQUET_PATH),
        ("val_scaled.parquet", VAL_SCALED_PARQUET_PATH),
        ("test_scaled.parquet", TEST_SCALED_PARQUET_PATH),
        ("train_pca95.parquet", TRAIN_PCA95_PARQUET_PATH),
        ("val_pca95.parquet", VAL_PCA95_PARQUET_PATH),
        ("test_pca95.parquet", TEST_PCA95_PARQUET_PATH),
    ]
    joblib_specs = [
        ("feature_engineer.joblib", FEATURE_ENGINEER_JOBLIB_PATH),
        ("robust_scaler.joblib", ROBUST_SCALER_JOBLIB_PATH),
        ("pca_95.joblib", PCA95_JOBLIB_PATH),
    ]
    rows = []
    for name, path in parquet_specs:
        assert os.path.isfile(path)
        meta = pq.read_metadata(path)
        rows.append(
            {
                "Artifact": name,
                "Type": "Parquet",
                "Rows": int(meta.num_rows),
                "Columns": int(meta.num_columns),
                "Size_MB": round(os.path.getsize(path) / (1024 ** 2), 2),
            }
        )
    for name, path in joblib_specs:
        assert os.path.isfile(path)
        rows.append(
            {
                "Artifact": name,
                "Type": "Joblib",
                "Rows": None,
                "Columns": None,
                "Size_MB": round(os.path.getsize(path) / (1024 ** 2), 4),
            }
        )
    return pd.DataFrame(rows)


def fit_and_export_phase2_representations(
    train_raw_path: str = TRAIN_RAW_PARQUET_PATH,
    val_raw_path: str = VAL_RAW_PARQUET_PATH,
    test_raw_path: str = TEST_RAW_PARQUET_PATH,
    redundant_drop_cols: list[str] | None = None,
    phase2_summary_json_path: str = "",
    target_col: str = "Attack",
    scatter_max_per_class: int = 1_500,
    seed: int = SEED,
) -> dict:
    drop_tuple = tuple(redundant_drop_cols or ())

    train_raw_df = pd.read_parquet(train_raw_path, engine="pyarrow")
    y_train = train_raw_df[target_col].copy()
    x_train_raw = train_raw_df.drop(columns=[target_col])
    del train_raw_df
    gc.collect()

    feature_engineer = NetFlowFeatureEngineer(
        drop_cols=drop_tuple,
        clip_quantiles=(0.0, 0.999),
        skew_threshold=1.0,
    )
    feature_engineer.fit(x_train_raw, y_train)
    x_train_eng = feature_engineer.transform(x_train_raw)
    _assert_finite_dataframe(x_train_eng)
    del x_train_raw
    gc.collect()

    skewness_df = (
        pd.DataFrame(feature_engineer.skewness_report_)
        .sort_values("Skew_Before_Log1p", key=np.abs, ascending=False)
        .reset_index(drop=True)
    )
    save_joblib_artifact(feature_engineer, FEATURE_ENGINEER_JOBLIB_PATH)

    scaler = PandasRobustScaler(quantile_range=(25.0, 75.0))
    scaler.fit(x_train_eng, y_train)
    zero_iqr_adjusted_cols = list(scaler.zero_iqr_adjusted_cols_)
    x_train_scaled = scaler.transform(x_train_eng)
    _assert_finite_dataframe(x_train_scaled)
    save_joblib_artifact(scaler, ROBUST_SCALER_JOBLIB_PATH)

    x_train_eng[target_col] = y_train
    save_parquet_artifact(x_train_eng, TRAIN_ENG_PARQUET_PATH)
    del x_train_eng
    gc.collect()

    n_eng_features = int(x_train_scaled.shape[1])
    scaled_feature_names = list(x_train_scaled.columns)
    full_pca = PCA(n_components=None, svd_solver="auto", random_state=seed)
    full_pca.fit(x_train_scaled.to_numpy(dtype=np.float32, copy=False))

    ev_pct = full_pca.explained_variance_ratio_ * 100.0
    cum_pct = np.cumsum(ev_pct)
    pca_variance_df = pd.DataFrame(
        {
            "Component": np.arange(1, len(ev_pct) + 1, dtype=np.int32),
            "Explained_Variance_Pct": np.round(ev_pct, 4),
            "Cumulative_Variance_Pct": np.round(cum_pct, 4),
        }
    )

    threshold_rows = []
    for thr in (90.0, 95.0, 99.0):
        idx = int(np.searchsorted(cum_pct, thr, side="left"))
        idx = min(idx, len(cum_pct) - 1)
        threshold_rows.append(
            {
                "Criterion": f"Variance_Ge_{int(thr)}Pct",
                "Components_Required": int(idx + 1),
                "Cumulative_Variance_Pct": round(float(cum_pct[idx]), 4),
            }
        )
    for fixed_k in (10, 15, 25):
        if fixed_k <= len(cum_pct):
            threshold_rows.append(
                {
                    "Criterion": f"Fixed_{fixed_k}_Components",
                    "Components_Required": int(fixed_k),
                    "Cumulative_Variance_Pct": round(float(cum_pct[fixed_k - 1]), 4),
                }
            )
    pca_thresholds_df = pd.DataFrame(threshold_rows)

    loading_rows = []
    for comp_idx in range(min(3, full_pca.components_.shape[0])):
        loadings = full_pca.components_[comp_idx]
        order = np.argsort(np.abs(loadings))[::-1][:8]
        for rank_idx, feat_idx in enumerate(order, start=1):
            val = float(loadings[feat_idx])
            loading_rows.append(
                {
                    "Component": f"PC{comp_idx + 1}",
                    "Rank": int(rank_idx),
                    "Feature": scaled_feature_names[int(feat_idx)],
                    "Loading": round(val, 4),
                    "Abs_Loading": round(abs(val), 4),
                }
            )
    pca_loadings_df = pd.DataFrame(loading_rows)

    scatter_pos, pca_scatter_counts_df = _sample_stratified_positions(
        y_train,
        max_per_class=scatter_max_per_class,
        seed=seed,
    )
    scatter_proj = full_pca.transform(
        x_train_scaled.iloc[scatter_pos].to_numpy(dtype=np.float32, copy=False)
    )[:, :2]
    pca_scatter_sample_df = pd.DataFrame(
        {
            "PC1": scatter_proj[:, 0].astype(np.float32),
            "PC2": scatter_proj[:, 1].astype(np.float32),
            target_col: y_train.iloc[scatter_pos].to_numpy(),
        }
    )

    pca_95 = PandasPCA(n_components=0.95, random_state=seed)
    pca_95.fit(x_train_scaled, y_train)
    n_pca95_components = int(len(pca_95.feature_names_out_))
    save_joblib_artifact(pca_95, PCA95_JOBLIB_PATH)

    x_train_pca95 = pca_95.transform(x_train_scaled)
    _assert_finite_dataframe(x_train_pca95)

    x_train_scaled[target_col] = y_train
    save_parquet_artifact(x_train_scaled, TRAIN_SCALED_PARQUET_PATH)
    del x_train_scaled
    gc.collect()

    x_train_pca95[target_col] = y_train
    save_parquet_artifact(x_train_pca95, TRAIN_PCA95_PARQUET_PATH)
    del x_train_pca95, y_train, full_pca
    gc.collect()

    split_export_specs = [
        (val_raw_path, VAL_ENG_PARQUET_PATH, VAL_SCALED_PARQUET_PATH, VAL_PCA95_PARQUET_PATH),
        (test_raw_path, TEST_ENG_PARQUET_PATH, TEST_SCALED_PARQUET_PATH, TEST_PCA95_PARQUET_PATH),
    ]
    for raw_p, eng_p, scaled_p, pca_p in split_export_specs:
        split_df = pd.read_parquet(raw_p, engine="pyarrow")
        y_split = split_df[target_col].copy()
        x_split_raw = split_df.drop(columns=[target_col])
        del split_df
        gc.collect()

        x_split_eng = feature_engineer.transform(x_split_raw)
        _assert_finite_dataframe(x_split_eng)
        del x_split_raw
        gc.collect()

        x_split_scaled = scaler.transform(x_split_eng)
        _assert_finite_dataframe(x_split_scaled)

        x_split_eng[target_col] = y_split
        save_parquet_artifact(x_split_eng, eng_p)
        del x_split_eng
        gc.collect()

        x_split_pca95 = pca_95.transform(x_split_scaled)
        _assert_finite_dataframe(x_split_pca95)

        x_split_scaled[target_col] = y_split
        save_parquet_artifact(x_split_scaled, scaled_p)
        del x_split_scaled
        gc.collect()

        x_split_pca95[target_col] = y_split
        save_parquet_artifact(x_split_pca95, pca_p)
        del x_split_pca95, y_split
        gc.collect()

    artifact_manifest_df = _build_artifact_manifest()

    if phase2_summary_json_path:
        summary_payload = {
            "seed": int(seed),
            "redundant_drop_cols": list(drop_tuple),
            "engineered_feature_count": n_eng_features,
            "engineered_feature_names": list(feature_engineer.feature_names_out_),
            "log1p_applied_cols": list(feature_engineer.log_cols_),
            "zero_iqr_adjusted_cols": zero_iqr_adjusted_cols,
            "pca95_component_count": n_pca95_components,
            "skewness_report": skewness_df.to_dict(orient="records"),
            "pca_thresholds": pca_thresholds_df.to_dict(orient="records"),
            "pca_variance": pca_variance_df.to_dict(orient="records"),
            "pca_top_loadings": pca_loadings_df.to_dict(orient="records"),
            "artifact_manifest": artifact_manifest_df.to_dict(orient="records"),
        }
        save_json_artifact(summary_payload, phase2_summary_json_path)

    return {
        "skewness_df": skewness_df,
        "zero_iqr_adjusted_cols": zero_iqr_adjusted_cols,
        "pca_variance_df": pca_variance_df,
        "pca_thresholds_df": pca_thresholds_df,
        "pca_loadings_df": pca_loadings_df,
        "pca_scatter_sample_df": pca_scatter_sample_df,
        "pca_scatter_counts_df": pca_scatter_counts_df,
        "pca95_component_count": n_pca95_components,
        "engineered_feature_count": n_eng_features,
        "artifact_manifest_df": artifact_manifest_df,
    }
