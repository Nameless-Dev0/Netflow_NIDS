import gc
import numpy as np
import pandas as pd

LEAKAGE_AUDIT_COLUMNS = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "MIN_TTL",
    "MAX_TTL",
]

DNS_FTP_COLUMNS = [
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
]

STRING_MISSING_TOKENS = {"", "nan", "null", "none", "inf", "-inf"}


def _format_scalar(val) -> str:
    if pd.isna(val):
        return "NaN"
    if isinstance(val, (np.integer, int)):
        return str(int(val))
    if isinstance(val, (np.floating, float)):
        fval = float(val)
        if np.isfinite(fval) and fval.is_integer():
            return str(int(fval))
        return f"{fval:.6g}"
    return str(val)


def _contingency_table(df: pd.DataFrame, col: str, target_col: str) -> pd.DataFrame:
    return (
        df.groupby([col, target_col], observed=True, dropna=False)
        .size()
        .unstack(fill_value=0)
    )


def audit_schema_and_dtypes(
    df: pd.DataFrame,
    expected_features: list[str],
    target_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    expected_all = list(expected_features) + list(target_cols)
    actual_cols = list(df.columns)
    present_features = [col for col in expected_features if col in actual_cols]
    missing_cols = [col for col in expected_all if col not in actual_cols]
    extra_cols = [col for col in actual_cols if col not in expected_all]
    mem_bytes = df.memory_usage(deep=True)
    total_mem_mb = float(mem_bytes.sum() / (1024 ** 2))

    summary_rows = [
        {"Check": "Row_Count", "Value": int(len(df))},
        {"Check": "Total_Column_Count", "Value": int(df.shape[1])},
        {"Check": "Expected_Feature_Count", "Value": int(len(expected_features))},
        {"Check": "Present_Expected_Feature_Count", "Value": int(len(present_features))},
        {"Check": "Target_Columns_Present", "Value": ", ".join([c for c in target_cols if c in actual_cols])},
        {"Check": "Missing_Expected_Column_Count", "Value": int(len(missing_cols))},
        {"Check": "Missing_Expected_Columns", "Value": ", ".join(missing_cols) if missing_cols else "None"},
        {"Check": "Unexpected_Extra_Column_Count", "Value": int(len(extra_cols))},
        {"Check": "Unexpected_Extra_Columns", "Value": ", ".join(extra_cols) if extra_cols else "None"},
        {"Check": "Total_Memory_MB", "Value": round(total_mem_mb, 2)},
    ]
    schema_summary_df = pd.DataFrame(summary_rows)

    dtype_rows = []
    for dtype_str in df.dtypes.astype(str).unique():
        cols_with_dtype = [col for col in actual_cols if str(df[col].dtype) == dtype_str]
        dtype_mem_mb = float(mem_bytes.loc[cols_with_dtype].sum() / (1024 ** 2))
        dtype_rows.append(
            {
                "Dtype": dtype_str,
                "Column_Count": int(len(cols_with_dtype)),
                "Memory_MB": round(dtype_mem_mb, 2),
                "Memory_Share_Pct": round((dtype_mem_mb / total_mem_mb) * 100.0, 2) if total_mem_mb > 0 else 0.0,
            }
        )
    dtype_summary_df = (
        pd.DataFrame(dtype_rows)
        .sort_values("Memory_MB", ascending=False)
        .reset_index(drop=True)
    )
    return schema_summary_df, dtype_summary_df


def audit_missing_and_infinite(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_rows = int(len(df))
    total_nulls = 0
    total_pos_inf = 0
    total_neg_inf = 0
    total_str_tokens = 0
    flagged_rows = []

    for col in df.columns:
        series = df[col]
        null_count = int(series.isna().sum())
        pos_inf_count = 0
        neg_inf_count = 0
        str_token_count = 0

        if pd.api.types.is_float_dtype(series.dtype):
            arr = series.to_numpy(copy=False)
            pos_inf_count = int(np.isposinf(arr).sum())
            neg_inf_count = int(np.isneginf(arr).sum())
        elif isinstance(series.dtype, pd.CategoricalDtype):
            bad_cats = [
                cat
                for cat in series.cat.categories
                if isinstance(cat, str) and cat.strip().lower() in STRING_MISSING_TOKENS
            ]
            if bad_cats:
                str_token_count = int(series.isin(bad_cats).sum())
        elif pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
            unique_vals = series.dropna().unique()
            bad_vals = [
                val
                for val in unique_vals
                if isinstance(val, str) and val.strip().lower() in STRING_MISSING_TOKENS
            ]
            if bad_vals:
                str_token_count = int(series.isin(bad_vals).sum())

        total_nulls += null_count
        total_pos_inf += pos_inf_count
        total_neg_inf += neg_inf_count
        total_str_tokens += str_token_count

        if null_count > 0 or pos_inf_count > 0 or neg_inf_count > 0 or str_token_count > 0:
            flagged_rows.append(
                {
                    "Column": col,
                    "Null_NaN_Count": null_count,
                    "Pos_Inf_Count": pos_inf_count,
                    "Neg_Inf_Count": neg_inf_count,
                    "String_Token_Count": str_token_count,
                    "Total_Flagged_Pct": round(
                        ((null_count + pos_inf_count + neg_inf_count + str_token_count) / total_rows) * 100.0,
                        6,
                    )
                    if total_rows > 0
                    else 0.0,
                }
            )

    handling_required = (total_nulls + total_pos_inf + total_neg_inf + total_str_tokens) > 0
    integrity_summary_df = pd.DataFrame(
        [
            {"Metric": "Total_Columns_Checked", "Value": int(df.shape[1])},
            {"Metric": "Total_Null_Or_NaN_Cells", "Value": int(total_nulls)},
            {"Metric": "Total_Positive_Inf_Cells", "Value": int(total_pos_inf)},
            {"Metric": "Total_Negative_Inf_Cells", "Value": int(total_neg_inf)},
            {"Metric": "Total_String_Missing_Token_Cells", "Value": int(total_str_tokens)},
            {"Metric": "Flagged_Column_Count", "Value": int(len(flagged_rows))},
            {"Metric": "Null_Or_Inf_Handling_Required", "Value": bool(handling_required)},
        ]
    )

    if flagged_rows:
        flagged_columns_df = pd.DataFrame(flagged_rows).sort_values(
            "Total_Flagged_Pct", ascending=False
        ).reset_index(drop=True)
    else:
        flagged_columns_df = pd.DataFrame(
            columns=[
                "Column",
                "Null_NaN_Count",
                "Pos_Inf_Count",
                "Neg_Inf_Count",
                "String_Token_Count",
                "Total_Flagged_Pct",
            ]
        )
    return integrity_summary_df, flagged_columns_df


def audit_negative_values(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_rows = int(len(df))
    check_cols = [col for col in feature_cols if col in df.columns]
    if "Label" in df.columns:
        check_cols.append("Label")

    numeric_checked = 0
    total_negative_cells = 0
    flagged_rows = []

    for col in check_cols:
        series = df[col]
        if not pd.api.types.is_numeric_dtype(series.dtype):
            continue
        numeric_checked += 1
        arr = series.to_numpy(copy=False)
        neg_count = int((arr < 0).sum())
        if neg_count > 0:
            total_negative_cells += neg_count
            flagged_rows.append(
                {
                    "Column": col,
                    "Negative_Count": neg_count,
                    "Negative_Pct": round((neg_count / total_rows) * 100.0, 6) if total_rows > 0 else 0.0,
                    "Min_Value": float(np.nanmin(arr)),
                    "Max_Value": float(np.nanmax(arr)),
                }
            )

    summary_df = pd.DataFrame(
        [
            {"Metric": "Numeric_Columns_Checked", "Value": int(numeric_checked)},
            {"Metric": "Columns_With_Negative_Values", "Value": int(len(flagged_rows))},
            {"Metric": "Total_Negative_Cells", "Value": int(total_negative_cells)},
        ]
    )

    if flagged_rows:
        flagged_df = pd.DataFrame(flagged_rows).sort_values(
            "Negative_Count", ascending=False
        ).reset_index(drop=True)
    else:
        flagged_df = pd.DataFrame(
            columns=["Column", "Negative_Count", "Negative_Pct", "Min_Value", "Max_Value"]
        )
    return summary_df, flagged_df


def audit_label_attack_consistency(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    ct = _contingency_table(df, "Attack", "Label")
    label_vals = list(ct.columns)
    unexpected_labels = [v for v in label_vals if pd.isna(v) or v not in (0, 1)]

    rows = []
    total_mismatches = 0
    for attack_name in ct.index:
        c0 = int(ct.loc[attack_name, 0]) if 0 in ct.columns else 0
        c1 = int(ct.loc[attack_name, 1]) if 1 in ct.columns else 0
        row_total = int(ct.loc[attack_name].sum())
        other_cnt = row_total - c0 - c1
        is_benign = str(attack_name).strip().lower() == "benign"
        expected_label = 0 if is_benign else 1
        mismatch_count = (c1 + other_cnt) if expected_label == 0 else (c0 + other_cnt)
        total_mismatches += mismatch_count
        rows.append(
            {
                "Attack": str(attack_name),
                "Label_0_Count": c0,
                "Label_1_Count": c1,
                "Other_Label_Count": other_cnt,
                "Expected_Label": expected_label,
                "Mismatch_Count": mismatch_count,
            }
        )

    label_crosstab_df = pd.DataFrame(rows).sort_values(
        ["Expected_Label", "Attack"], ascending=[True, True]
    ).reset_index(drop=True)

    consistency_summary_df = pd.DataFrame(
        [
            {"Metric": "Distinct_Attack_Classes", "Value": int(len(label_crosstab_df))},
            {"Metric": "Distinct_Label_Values", "Value": ", ".join([_format_scalar(v) for v in label_vals])},
            {"Metric": "Unexpected_Label_Values", "Value": ", ".join([_format_scalar(v) for v in unexpected_labels]) if unexpected_labels else "None"},
            {"Metric": "Total_Label_Attack_Mismatches", "Value": int(total_mismatches)},
            {"Metric": "Consistent_Mapping", "Value": bool(total_mismatches == 0 and len(unexpected_labels) == 0)},
        ]
    )
    return consistency_summary_df, label_crosstab_df


def audit_class_distribution(
    df: pd.DataFrame,
    target_col: str = "Attack",
) -> pd.DataFrame:
    counts = df[target_col].value_counts(dropna=False).sort_values(ascending=False)
    total_n = int(counts.sum())
    num_classes = int(len(counts))
    majority_n = int(counts.iloc[0]) if num_classes > 0 else 0

    rows = []
    for cls_name, cls_count in counts.items():
        nc = int(cls_count)
        pct = (nc / total_n) * 100.0 if total_n > 0 else 0.0
        ratio = (majority_n / nc) if nc > 0 else 0.0
        weight = (total_n / (num_classes * nc)) if (num_classes > 0 and nc > 0) else 0.0
        rows.append(
            {
                "Attack": str(cls_name),
                "Count": nc,
                "Percentage": round(pct, 4),
                "Imbalance_Ratio_vs_Majority": round(ratio, 1),
                "Inverse_Frequency_Weight": round(weight, 4),
                "Minority_Under_1Pct": bool(pct < 1.0),
            }
        )
    return pd.DataFrame(rows)


def audit_duplicates_and_conflicts(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "Attack",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total_rows = int(len(df))
    feat_list = [col for col in feature_cols if col in df.columns]

    exact_dup_first = df.duplicated(keep="first")
    exact_dup_all = df.duplicated(keep=False)
    exact_extra_count = int(exact_dup_first.sum())
    exact_involved_count = int(exact_dup_all.sum())
    unique_full_rows = total_rows - exact_extra_count

    per_class_rows = []
    class_totals = df[target_col].value_counts(dropna=False)
    class_dups = df.loc[exact_dup_first, target_col].value_counts(dropna=False)
    for cls_name, cls_total in class_totals.items():
        tot = int(cls_total)
        extra = int(class_dups.get(cls_name, 0))
        kept = tot - extra
        per_class_rows.append(
            {
                "Attack": str(cls_name),
                "Total_Rows": tot,
                "Unique_Rows_Kept": kept,
                "Extra_Duplicate_Rows": extra,
                "Extra_Duplicate_Pct": round((extra / tot) * 100.0, 2) if tot > 0 else 0.0,
            }
        )
    per_class_dup_df = (
        pd.DataFrame(per_class_rows)
        .sort_values("Extra_Duplicate_Rows", ascending=False)
        .reset_index(drop=True)
    )

    del exact_dup_first, exact_dup_all
    gc.collect()

    feat_target_cols = feat_list + [target_col]
    dup_xy_first = df.duplicated(subset=feat_target_cols, keep="first")
    unique_xy_count = int((~dup_xy_first).sum())
    dup_x_first = df.duplicated(subset=feat_list, keep="first")
    unique_x_count = int((~dup_x_first).sum())

    del dup_x_first
    gc.collect()

    conflict_vector_count = 0
    conflict_affected_rows = 0
    conflict_pair_rows = []

    if unique_xy_count > unique_x_count:
        dedup_xy = df.loc[~dup_xy_first, feat_target_cols]
        del dup_xy_first
        gc.collect()

        conflict_mask_xy = dedup_xy.duplicated(subset=feat_list, keep=False)
        conflict_xy = dedup_xy.loc[conflict_mask_xy].copy()
        del dedup_xy, conflict_mask_xy
        gc.collect()

        conflict_keys = conflict_xy.loc[:, feat_list].drop_duplicates().reset_index(drop=True)
        conflict_vector_count = int(len(conflict_keys))
        conflict_keys["conflict_gid"] = np.arange(conflict_vector_count, dtype=np.int64)

        cand_x = df.loc[df.duplicated(subset=feat_list, keep=False), feat_list]
        merged_affected = cand_x.merge(
            conflict_keys.loc[:, feat_list],
            on=feat_list,
            how="inner",
        )
        conflict_affected_rows = int(len(merged_affected))
        del cand_x, merged_affected
        gc.collect()

        labeled_conflicts = conflict_xy.merge(conflict_keys, on=feat_list, how="inner")
        del conflict_xy, conflict_keys
        gc.collect()

        labeled_conflicts["attack_str"] = labeled_conflicts[target_col].astype(str)
        labeled_conflicts = labeled_conflicts.loc[:, ["conflict_gid", "attack_str"]].sort_values(
            ["conflict_gid", "attack_str"]
        )
        gids = labeled_conflicts["conflict_gid"].to_numpy()
        labels_arr = labeled_conflicts["attack_str"].to_numpy()

        combo_counts: dict[str, int] = {}
        start_idx = 0
        n_items = len(gids)
        while start_idx < n_items:
            current_gid = gids[start_idx]
            end_idx = start_idx + 1
            while end_idx < n_items and gids[end_idx] == current_gid:
                end_idx += 1
            combo = " | ".join(labels_arr[start_idx:end_idx])
            combo_counts[combo] = combo_counts.get(combo, 0) + 1
            start_idx = end_idx

        del labeled_conflicts
        gc.collect()

        sorted_combos = sorted(combo_counts.items(), key=lambda x: x[1], reverse=True)[:15]
        for combo_str, vec_cnt in sorted_combos:
            conflict_pair_rows.append(
                {
                    "Conflicting_Attack_Classes": combo_str,
                    "Distinct_Feature_Vectors": int(vec_cnt),
                }
            )
    else:
        del dup_xy_first
        gc.collect()

    dup_summary_df = pd.DataFrame(
        [
            {"Metric": "Total_Rows", "Value": total_rows},
            {"Metric": "Unique_Full_45Col_Rows", "Value": unique_full_rows},
            {"Metric": "Exact_Extra_Duplicate_Rows", "Value": exact_extra_count},
            {
                "Metric": "Exact_Extra_Duplicate_Pct",
                "Value": round((exact_extra_count / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
            },
            {"Metric": "Exact_Rows_In_Duplicate_Groups", "Value": exact_involved_count},
            {"Metric": "Unique_43Feature_Vectors", "Value": unique_x_count},
            {"Metric": "Unique_43Feature_Plus_Attack_Pairs", "Value": unique_xy_count},
            {"Metric": "Conflicting_Distinct_Feature_Vectors", "Value": conflict_vector_count},
            {"Metric": "Conflicting_Total_Rows_Affected", "Value": conflict_affected_rows},
            {
                "Metric": "Conflicting_Rows_Pct",
                "Value": round((conflict_affected_rows / total_rows) * 100.0, 4) if total_rows > 0 else 0.0,
            },
        ]
    )

    if conflict_pair_rows:
        conflict_pairs_df = pd.DataFrame(conflict_pair_rows)
    else:
        conflict_pairs_df = pd.DataFrame(
            columns=["Conflicting_Attack_Classes", "Distinct_Feature_Vectors"]
        )
    return dup_summary_df, per_class_dup_df, conflict_pairs_df


def audit_variance(
    df: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_rows = int(len(df))
    rows = []

    for col in feature_cols:
        if col not in df.columns:
            continue
        series = df[col]
        vc = series.value_counts(dropna=False)
        n_unique = int(len(vc))
        top_val = _format_scalar(vc.index[0]) if n_unique > 0 else "None"
        top_cnt = int(vc.iloc[0]) if n_unique > 0 else 0
        top_pct = (top_cnt / total_rows) * 100.0 if total_rows > 0 else 0.0
        if n_unique >= 2 and int(vc.iloc[1]) > 0:
            freq_ratio = round(top_cnt / int(vc.iloc[1]), 2)
        else:
            freq_ratio = None

        if pd.api.types.is_numeric_dtype(series.dtype):
            std_dev = round(float(series.astype(np.float64).std()), 6)
        else:
            std_dev = None

        is_zero = n_unique <= 1
        is_near_zero = (n_unique > 1) and (top_pct >= 99.0)
        rows.append(
            {
                "Feature": col,
                "Dtype": str(series.dtype),
                "Unique_Values": n_unique,
                "Top_Value": top_val,
                "Top_Value_Pct": round(top_pct, 4),
                "Freq_Ratio_Top1_Top2": freq_ratio,
                "Std_Dev": std_dev,
                "Is_Zero_Variance": bool(is_zero),
                "Is_Near_Zero_Variance": bool(is_near_zero),
            }
        )

    variance_df = (
        pd.DataFrame(rows)
        .sort_values(["Top_Value_Pct", "Unique_Values"], ascending=[False, True])
        .reset_index(drop=True)
    )
    flagged_variance_df = variance_df.loc[
        variance_df["Is_Zero_Variance"] | variance_df["Is_Near_Zero_Variance"]
    ].reset_index(drop=True)
    return variance_df, flagged_variance_df


def _top_value_purity_table(
    ct: pd.DataFrame,
    feature_name: str,
    total_n: float,
    top_k: int,
) -> pd.DataFrame:
    row_totals = ct.sum(axis=1)
    top_idx = row_totals.sort_values(ascending=False).head(top_k).index
    rows = []
    for val in top_idx:
        row_counts = ct.loc[val]
        flow_cnt = int(row_counts.sum())
        dom_attack = str(row_counts.idxmax())
        dom_cnt = int(row_counts.max())
        purity_pct = (dom_cnt / flow_cnt) * 100.0 if flow_cnt > 0 else 0.0
        classes_present = int((row_counts > 0).sum())
        entry = {
            "Value": _format_scalar(val),
            "Flow_Count": flow_cnt,
            "Dataset_Share_Pct": round((flow_cnt / total_n) * 100.0, 4) if total_n > 0 else 0.0,
            "Dominant_Attack": dom_attack,
            "Dominant_Purity_Pct": round(purity_pct, 2),
            "Classes_Present": classes_present,
        }
        if feature_name == "L4_DST_PORT":
            ordered = {"L4_DST_PORT": entry.pop("Value")}
            ordered.update(entry)
            rows.append(ordered)
        else:
            ordered = {"Feature": feature_name}
            ordered.update(entry)
            rows.append(ordered)
    return pd.DataFrame(rows)


def audit_host_port_ttl_leakage(
    df: pd.DataFrame,
    target_col: str = "Attack",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    total_n = float(len(df))
    summary_rows = []
    ttl_parts = []
    dst_port_purity_df = pd.DataFrame()
    fingerprint_rows = []

    for col in LEAKAGE_AUDIT_COLUMNS:
        if col not in df.columns:
            continue
        ct = _contingency_table(df, col, target_col)
        counts = ct.to_numpy(dtype=np.float64)
        row_totals = counts.sum(axis=1)
        row_max = counts.max(axis=1)
        col_totals = counts.sum(axis=0)

        top_pos = int(np.argmax(row_totals))
        top_val = _format_scalar(ct.index[top_pos])
        top_share_pct = (float(row_totals[top_pos]) / total_n) * 100.0 if total_n > 0 else 0.0
        weighted_purity_pct = (float(row_max.sum()) / total_n) * 100.0 if total_n > 0 else 0.0

        support_mask = row_totals >= 10
        row_purity = np.divide(row_max, row_totals, out=np.zeros_like(row_max), where=row_totals > 0)
        ge95_pct = (float(row_totals[support_mask & (row_purity >= 0.95)].sum()) / total_n) * 100.0 if total_n > 0 else 0.0
        ge99_pct = (float(row_totals[support_mask & (row_purity >= 0.99)].sum()) / total_n) * 100.0 if total_n > 0 else 0.0

        p_x = row_totals / total_n if total_n > 0 else row_totals
        p_y = col_totals / total_n if total_n > 0 else col_totals
        h_y = float(-np.sum(p_y[p_y > 0] * np.log(p_y[p_y > 0])))
        nz_r, nz_c = np.nonzero(counts)
        p_xy_nz = counts[nz_r, nz_c] / total_n if total_n > 0 else np.array([], dtype=np.float64)
        outer_nz = p_x[nz_r] * p_y[nz_c]
        mi = float(np.sum(p_xy_nz * np.log(p_xy_nz / outer_nz))) if p_xy_nz.size > 0 else 0.0
        nmi_pct = (mi / h_y) * 100.0 if h_y > 0 else 0.0

        summary_rows.append(
            {
                "Feature": col,
                "Unique_Values": int(len(ct.index)),
                "Top_Value": top_val,
                "Top_Value_Share_Pct": round(top_share_pct, 2),
                "Weighted_Majority_Purity_Pct": round(weighted_purity_pct, 2),
                "Flows_In_Ge95Pct_Pure_Values_Pct": round(ge95_pct, 2),
                "Flows_In_Ge99Pct_Pure_Values_Pct": round(ge99_pct, 2),
                "Normalized_Mutual_Info_Pct": round(nmi_pct, 2),
            }
        )

        if col in ("MIN_TTL", "MAX_TTL"):
            ttl_parts.append(_top_value_purity_table(ct, col, total_n, top_k=12))

        if col == "L4_DST_PORT":
            dst_port_purity_df = _top_value_purity_table(ct, col, total_n, top_k=15)

        if col in ("MIN_TTL", "MAX_TTL", "L4_DST_PORT"):
            for cls_idx, cls_name in enumerate(ct.columns):
                cls_total = float(col_totals[cls_idx])
                if cls_total <= 0:
                    continue
                cls_col = counts[:, cls_idx]
                dom_pos = int(np.argmax(cls_col))
                dom_count = float(cls_col[dom_pos])
                val_total = float(row_totals[dom_pos])
                fingerprint_rows.append(
                    {
                        "Attack": str(cls_name),
                        "Feature": col,
                        "Dominant_Value": _format_scalar(ct.index[dom_pos]),
                        "Within_Class_Share_Pct": round((dom_count / cls_total) * 100.0, 2),
                        "Single_Class_Purity_Pct": round((dom_count / val_total) * 100.0, 2) if val_total > 0 else 0.0,
                        "Flow_Count": int(dom_count),
                    }
                )

        del ct
        gc.collect()

    leakage_summary_df = pd.DataFrame(summary_rows)
    ttl_purity_df = pd.concat(ttl_parts, ignore_index=True) if ttl_parts else pd.DataFrame()
    class_fingerprint_df = (
        pd.DataFrame(fingerprint_rows)
        .sort_values(["Attack", "Feature"])
        .reset_index(drop=True)
    )
    return leakage_summary_df, ttl_purity_df, dst_port_purity_df, class_fingerprint_df


def audit_duration_wraparound(
    df: pd.DataFrame,
    target_col: str = "Attack",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    total_rows = int(len(df))
    dur_ms = df["FLOW_DURATION_MILLISECONDS"].to_numpy(dtype=np.float64, copy=False)
    dur_in = df["DURATION_IN"].to_numpy(dtype=np.float64, copy=False)
    dur_out = df["DURATION_OUT"].to_numpy(dtype=np.float64, copy=False)

    zero_mask = dur_ms == 0
    wrap_ge_mask = dur_ms >= 4_294_000.0
    wrap_band_mask = (dur_ms >= 4_294_000.0) & (dur_ms <= 4_295_000.0)
    max_in_out = np.maximum(dur_in, dur_out)
    mismatch_mask = wrap_ge_mask & (max_in_out < 100.0)

    wrap_count = int(wrap_ge_mask.sum())
    wrap_band_count = int(wrap_band_mask.sum())
    mismatch_count = int(mismatch_mask.sum())

    if wrap_count > 0:
        wrap_in_med = float(np.nanmedian(dur_in[wrap_ge_mask]))
        wrap_in_max = float(np.nanmax(dur_in[wrap_ge_mask]))
        wrap_out_med = float(np.nanmedian(dur_out[wrap_ge_mask]))
        wrap_out_max = float(np.nanmax(dur_out[wrap_ge_mask]))
    else:
        wrap_in_med = 0.0
        wrap_in_max = 0.0
        wrap_out_med = 0.0
        wrap_out_max = 0.0

    quantiles = np.nanpercentile(dur_ms, [0, 50, 95, 99, 100])
    summary_df = pd.DataFrame(
        [
            {"Metric": "Min_ms", "Value": round(float(quantiles[0]), 2)},
            {"Metric": "Median_p50_ms", "Value": round(float(quantiles[1]), 2)},
            {"Metric": "p95_ms", "Value": round(float(quantiles[2]), 2)},
            {"Metric": "p99_ms", "Value": round(float(quantiles[3]), 2)},
            {"Metric": "Max_ms", "Value": round(float(quantiles[4]), 2)},
            {"Metric": "Zero_Duration_Count", "Value": int(zero_mask.sum())},
            {
                "Metric": "Zero_Duration_Pct",
                "Value": round((float(zero_mask.sum()) / total_rows) * 100.0, 2) if total_rows > 0 else 0.0,
            },
            {"Metric": "Wraparound_Ge_4294000_Count", "Value": wrap_count},
            {
                "Metric": "Wraparound_Ge_4294000_Pct",
                "Value": round((wrap_count / total_rows) * 100.0, 4) if total_rows > 0 else 0.0,
            },
            {"Metric": "Wraparound_Band_4294000_To_4295000_Count", "Value": wrap_band_count},
            {"Metric": "Wraparound_DURATION_IN_Median_s", "Value": round(wrap_in_med, 2)},
            {"Metric": "Wraparound_DURATION_IN_Max_s", "Value": round(wrap_in_max, 2)},
            {"Metric": "Wraparound_DURATION_OUT_Median_s", "Value": round(wrap_out_med, 2)},
            {"Metric": "Wraparound_DURATION_OUT_Max_s", "Value": round(wrap_out_max, 2)},
            {"Metric": "Wraparound_With_Max_InOut_Lt_100s_Count", "Value": mismatch_count},
            {
                "Metric": "Wraparound_Mismatch_Share_Of_Wraparounds_Pct",
                "Value": round((mismatch_count / wrap_count) * 100.0, 2) if wrap_count > 0 else 0.0,
            },
        ]
    )

    class_totals = df[target_col].value_counts(dropna=False)
    wrap_series = pd.Series(wrap_ge_mask, index=df.index)
    wrap_by_class = (
        df.loc[wrap_series, target_col].value_counts(dropna=False)
        if wrap_count > 0
        else pd.Series(dtype=np.int64)
    )
    rows = []
    for cls_name, cls_tot in class_totals.items():
        tot = int(cls_tot)
        w_cnt = int(wrap_by_class.get(cls_name, 0))
        rows.append(
            {
                "Attack": str(cls_name),
                "Total_Flows": tot,
                "Wraparound_Count": w_cnt,
                "Share_Of_Class_Pct": round((w_cnt / tot) * 100.0, 4) if tot > 0 else 0.0,
                "Share_Of_All_Wraparounds_Pct": round((w_cnt / wrap_count) * 100.0, 2) if wrap_count > 0 else 0.0,
            }
        )
    wrap_per_class_df = (
        pd.DataFrame(rows)
        .sort_values("Wraparound_Count", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, wrap_per_class_df


def audit_icmp_artifacts(df: pd.DataFrame) -> pd.DataFrame:
    proto = df["PROTOCOL"].to_numpy(copy=False)
    icmp_type = df["ICMP_TYPE"].to_numpy(dtype=np.float64, copy=False)
    icmp_ipv4 = df["ICMP_IPV4_TYPE"].to_numpy(dtype=np.float64, copy=False)

    groups = [
        ("ICMPv4_Protocol_1", proto == 1),
        ("TCP_Protocol_6", proto == 6),
        ("UDP_Protocol_17", proto == 17),
    ]
    if bool((proto == 58).any()):
        groups.append(("ICMPv6_Protocol_58", proto == 58))
        other_mask = ~np.isin(proto, [1, 6, 17, 58])
    else:
        other_mask = ~np.isin(proto, [1, 6, 17])
    groups.append(("Other_Non_ICMP_Protocols", other_mask))
    groups.append(("All_Non_ICMP_Protocol_Ne_1", proto != 1))

    rows = []
    for label, mask in groups:
        cnt = int(mask.sum())
        if cnt == 0:
            rows.append(
                {
                    "Protocol_Group": label,
                    "Flow_Count": 0,
                    "ICMP_TYPE_NonZero_Count": 0,
                    "ICMP_TYPE_NonZero_Pct": 0.0,
                    "ICMP_IPV4_TYPE_NonZero_Count": 0,
                    "ICMP_IPV4_TYPE_NonZero_Pct": 0.0,
                    "Div256_Exact_Match_Pct": 0.0,
                }
            )
            continue
        it_sub = icmp_type[mask]
        iv_sub = icmp_ipv4[mask]
        it_nz = int((it_sub != 0).sum())
        iv_nz = int((iv_sub != 0).sum())
        exact_match = int((np.floor_divide(it_sub, 256.0) == iv_sub).sum())
        rows.append(
            {
                "Protocol_Group": label,
                "Flow_Count": cnt,
                "ICMP_TYPE_NonZero_Count": it_nz,
                "ICMP_TYPE_NonZero_Pct": round((it_nz / cnt) * 100.0, 4),
                "ICMP_IPV4_TYPE_NonZero_Count": iv_nz,
                "ICMP_IPV4_TYPE_NonZero_Pct": round((iv_nz / cnt) * 100.0, 4),
                "Div256_Exact_Match_Pct": round((exact_match / cnt) * 100.0, 4),
            }
        )
    return pd.DataFrame(rows)


def audit_dns_ftp_columns(
    df: pd.DataFrame,
    target_col: str = "Attack",
) -> pd.DataFrame:
    total_rows = int(len(df))
    rows = []
    for col in DNS_FTP_COLUMNS:
        if col not in df.columns:
            continue
        series = df[col]
        arr = series.to_numpy(dtype=np.float64, copy=False)
        nz_mask = arr != 0
        nz_count = int(nz_mask.sum())
        zero_count = total_rows - nz_count

        if nz_count > 0:
            nz_series = series.loc[nz_mask]
            nz_vc = nz_series.value_counts(dropna=False)
            unique_nz = int(len(nz_vc))
            min_nz = round(float(np.nanmin(arr[nz_mask])), 4)
            max_nz = round(float(np.nanmax(arr[nz_mask])), 4)
            probs = nz_vc.to_numpy(dtype=np.float64) / float(nz_count)
            entropy_bits = round(float(-np.sum(probs[probs > 0] * np.log2(probs[probs > 0]))), 4)
            atk_vc = df.loc[nz_mask, target_col].value_counts(dropna=False)
            dom_atk = str(atk_vc.index[0])
            dom_atk_share = round((int(atk_vc.iloc[0]) / float(nz_count)) * 100.0, 2)
        else:
            unique_nz = 0
            min_nz = None
            max_nz = None
            entropy_bits = 0.0
            dom_atk = "None"
            dom_atk_share = 0.0

        rows.append(
            {
                "Feature": col,
                "Zero_Count": zero_count,
                "Zero_Pct": round((zero_count / total_rows) * 100.0, 4) if total_rows > 0 else 0.0,
                "NonZero_Count": nz_count,
                "NonZero_Pct": round((nz_count / total_rows) * 100.0, 4) if total_rows > 0 else 0.0,
                "Unique_NonZero_Values": unique_nz,
                "Min_NonZero": min_nz,
                "Max_NonZero": max_nz,
                "Dominant_Attack_On_NonZero": dom_atk,
                "Dominant_Attack_Share_On_NonZero_Pct": dom_atk_share,
                "NonZero_Entropy_Bits": entropy_bits,
            }
        )
    return pd.DataFrame(rows)


def _metric_lookup(summary_df: pd.DataFrame, key_col: str, key_val: str, val_col: str = "Value"):
    matched = summary_df.loc[summary_df[key_col] == key_val, val_col]
    if matched.empty:
        return None
    return matched.iloc[0]


def build_phase1_audit_summary(
    df: pd.DataFrame,
    expected_features: list[str],
    schema_summary_df: pd.DataFrame,
    integrity_summary_df: pd.DataFrame,
    negative_summary_df: pd.DataFrame,
    consistency_summary_df: pd.DataFrame,
    class_dist_df: pd.DataFrame,
    dup_summary_df: pd.DataFrame,
    variance_df: pd.DataFrame,
    leakage_summary_df: pd.DataFrame,
    duration_summary_df: pd.DataFrame,
    icmp_df: pd.DataFrame,
    dns_ftp_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    var_map = variance_df.set_index("Feature").to_dict(orient="index")
    leak_map = leakage_summary_df.set_index("Feature").to_dict(orient="index")
    dns_ftp_map = dns_ftp_df.set_index("Feature").to_dict(orient="index")

    min_ttl_arr = df["MIN_TTL"].to_numpy(copy=False)
    max_ttl_arr = df["MAX_TTL"].to_numpy(copy=False)
    ttl_equal_pct = round(float((min_ttl_arr == max_ttl_arr).mean() * 100.0), 4) if len(df) > 0 else 0.0

    wrap_cnt = int(_metric_lookup(duration_summary_df, "Metric", "Wraparound_Ge_4294000_Count") or 0)
    wrap_pct = float(_metric_lookup(duration_summary_df, "Metric", "Wraparound_Ge_4294000_Pct") or 0.0)
    wrap_mismatch_pct = float(
        _metric_lookup(duration_summary_df, "Metric", "Wraparound_Mismatch_Share_Of_Wraparounds_Pct") or 0.0
    )

    non_icmp_row = icmp_df.loc[icmp_df["Protocol_Group"] == "All_Non_ICMP_Protocol_Ne_1"]
    non_icmp_it_nz_pct = float(non_icmp_row["ICMP_TYPE_NonZero_Pct"].iloc[0]) if not non_icmp_row.empty else 0.0
    non_icmp_iv_nz_pct = float(non_icmp_row["ICMP_IPV4_TYPE_NonZero_Pct"].iloc[0]) if not non_icmp_row.empty else 0.0
    div256_match_pct = float(non_icmp_row["Div256_Exact_Match_Pct"].iloc[0]) if not non_icmp_row.empty else 0.0

    disp_rows = []
    for col in list(expected_features) + ["Label", "Attack"]:
        if col not in df.columns:
            continue
        dtype_str = str(df[col].dtype)
        if col == "Label":
            mismatches = int(_metric_lookup(consistency_summary_df, "Metric", "Total_Label_Attack_Mismatches") or 0)
            disp_rows.append(
                {
                    "Column": col,
                    "Role": "Binary_Target",
                    "Dtype": dtype_str,
                    "Unique_Values": int(df[col].nunique(dropna=False)),
                    "Top_Value_Pct": round(float(df[col].value_counts(normalize=True, dropna=False).iloc[0] * 100.0), 4),
                    "Key_Audit_Evidence": f"Mismatches vs Attack={mismatches}",
                    "Phase2_Candidate_Action": "Drop_Target_Leakage",
                }
            )
            continue

        if col == "Attack":
            disp_rows.append(
                {
                    "Column": col,
                    "Role": "Multiclass_Target",
                    "Dtype": dtype_str,
                    "Unique_Values": int(len(class_dist_df)),
                    "Top_Value_Pct": float(class_dist_df["Percentage"].iloc[0]),
                    "Key_Audit_Evidence": f"Classes={len(class_dist_df)}, minority_under_1pct={int(class_dist_df['Minority_Under_1Pct'].sum())}",
                    "Phase2_Candidate_Action": "Keep_Target",
                }
            )
            continue

        vinfo = var_map.get(col, {})
        n_uniq = int(vinfo.get("Unique_Values", 0))
        top_pct = float(vinfo.get("Top_Value_Pct", 0.0))
        is_zero = bool(vinfo.get("Is_Zero_Variance", False))
        is_near = bool(vinfo.get("Is_Near_Zero_Variance", False))

        if col in ("IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT"):
            linfo = leak_map.get(col, {})
            evidence = (
                f"Weighted_purity={linfo.get('Weighted_Majority_Purity_Pct')}%, "
                f"NMI={linfo.get('Normalized_Mutual_Info_Pct')}%"
            )
            action = "Drop_Identifier_Leakage"
        elif col in ("L4_DST_PORT", "MIN_TTL", "MAX_TTL"):
            linfo = leak_map.get(col, {})
            ge95 = float(linfo.get("Flows_In_Ge95Pct_Pure_Values_Pct", 0.0))
            nmi = float(linfo.get("Normalized_Mutual_Info_Pct", 0.0))
            extra = f", MIN_eq_MAX={ttl_equal_pct}%" if col in ("MIN_TTL", "MAX_TTL") else ""
            evidence = f"Weighted_purity={linfo.get('Weighted_Majority_Purity_Pct')}%, ge95_pure_flows={ge95}%, NMI={nmi}%{extra}"
            action = "Review_Drop_Testbed_Leakage" if ge95 >= 50.0 or nmi >= 35.0 else "Review_Keep_Monitor_Leakage"
        elif col == "FLOW_DURATION_MILLISECONDS":
            evidence = f"Wraparound_ge_4294000={wrap_cnt} ({wrap_pct}%), mismatch_vs_in_out={wrap_mismatch_pct}%"
            action = "Review_Drop_Or_Repair_Wraparound" if wrap_cnt > 0 else "Keep_Audit_Transform"
        elif col in ("ICMP_TYPE", "ICMP_IPV4_TYPE"):
            nz_pct = non_icmp_it_nz_pct if col == "ICMP_TYPE" else non_icmp_iv_nz_pct
            evidence = f"Non_ICMP_nonzero={nz_pct}%, div256_match={div256_match_pct}%"
            action = "Review_Drop_Exporter_Artifact" if nz_pct > 0 else "Review_Redundant_Pair"
        elif col == "DNS_QUERY_ID":
            dinfo = dns_ftp_map.get(col, {})
            evidence = (
                f"Zero={dinfo.get('Zero_Pct')}%, unique_nz={dinfo.get('Unique_NonZero_Values')}, "
                f"entropy={dinfo.get('NonZero_Entropy_Bits')} bits"
            )
            action = "Drop_Random_Transaction_ID"
        elif col in DNS_FTP_COLUMNS:
            dinfo = dns_ftp_map.get(col, {})
            evidence = (
                f"Zero={dinfo.get('Zero_Pct')}%, unique_nz={dinfo.get('Unique_NonZero_Values')}, "
                f"dom_nz_attack={dinfo.get('Dominant_Attack_On_NonZero')} ({dinfo.get('Dominant_Attack_Share_On_NonZero_Pct')}%)"
            )
            action = "Review_Sparse_Protocol_Feature"
        elif is_zero:
            evidence = f"Constant value={vinfo.get('Top_Value')}"
            action = "Drop_Zero_Variance"
        elif is_near:
            evidence = f"Near_zero_var top_pct={top_pct}%"
            action = "Review_Near_Zero_Variance"
        else:
            evidence = f"Unique={n_uniq}, top_pct={top_pct}%"
            action = "Keep_For_Phase2_Analysis"

        disp_rows.append(
            {
                "Column": col,
                "Role": "Feature",
                "Dtype": dtype_str,
                "Unique_Values": n_uniq,
                "Top_Value_Pct": round(top_pct, 4),
                "Key_Audit_Evidence": evidence,
                "Phase2_Candidate_Action": action,
            }
        )

    disposition_df = pd.DataFrame(disp_rows)

    audit_payload = {
        "schema_summary": schema_summary_df.to_dict(orient="records"),
        "integrity_summary": integrity_summary_df.to_dict(orient="records"),
        "negative_values_summary": negative_summary_df.to_dict(orient="records"),
        "label_attack_consistency": consistency_summary_df.to_dict(orient="records"),
        "class_distribution": class_dist_df.to_dict(orient="records"),
        "duplicate_and_conflict_summary": dup_summary_df.to_dict(orient="records"),
        "leakage_summary": leakage_summary_df.to_dict(orient="records"),
        "min_ttl_equals_max_ttl_pct": ttl_equal_pct,
        "duration_wraparound_summary": duration_summary_df.to_dict(orient="records"),
        "icmp_artifacts": icmp_df.to_dict(orient="records"),
        "dns_ftp_sparsity": dns_ftp_df.to_dict(orient="records"),
        "column_disposition": disposition_df.to_dict(orient="records"),
    }
    return disposition_df, audit_payload
