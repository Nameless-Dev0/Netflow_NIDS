import gc
import json
import math
import os
import random
import joblib
import numpy as np
import pandas as pd

SEED = 42
RAW_CSV_PATH = "/content/drive/MyDrive/GP_WORK/data/NF-ToN-IoT-v2.csv"
ARTIFACTS_DIR = "/content/drive/MyDrive/GP_WORK/artifacts"
RAW_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/nf_ton_iot_v2_raw.parquet"
AUDIT_SUMMARY_JSON_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/audit_summary.json"
CLEANING_SPLIT_META_JSON_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/cleaning_split_meta.json"
PREPROCESS_SUMMARY_JSON_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/preprocess_summary.json"
TRAIN_RAW_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/train_raw.parquet"
VAL_RAW_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/val_raw.parquet"
TEST_RAW_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_raw.parquet"
TRAIN_ENG_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/train_engineered.parquet"
VAL_ENG_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/val_engineered.parquet"
TEST_ENG_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_engineered.parquet"
TRAIN_SCALED_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/train_scaled.parquet"
VAL_SCALED_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/val_scaled.parquet"
TEST_SCALED_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_scaled.parquet"
TRAIN_PCA95_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/train_pca95.parquet"
VAL_PCA95_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/val_pca95.parquet"
TEST_PCA95_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_pca95.parquet"
FEATURE_ENGINEER_JOBLIB_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/feature_engineer.joblib"
ROBUST_SCALER_JOBLIB_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/robust_scaler.joblib"
PCA95_JOBLIB_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/pca_95.joblib"
GRID_RESULTS_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/grid_search_results.parquet"
BEST_MODELS_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/best_validation_models.parquet"
TUNING_SUMMARY_JSON_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/tuning_summary.json"
EVAL_COMPARISON_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_model_comparison.parquet"
EVAL_PER_CLASS_F1_PARQUET_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_per_class_f1.parquet"
EVAL_SUMMARY_JSON_PATH = "/content/drive/MyDrive/GP_WORK/artifacts/test_evaluation_summary.json"

EXPECTED_FEATURES = [
    "IPV4_SRC_ADDR",
    "IPV4_DST_ADDR",
    "L4_SRC_PORT",
    "L4_DST_PORT",
    "PROTOCOL",
    "L7_PROTO",
    "IN_BYTES",
    "OUT_BYTES",
    "IN_PKTS",
    "OUT_PKTS",
    "FLOW_DURATION_MILLISECONDS",
    "TCP_FLAGS",
    "CLIENT_TCP_FLAGS",
    "SERVER_TCP_FLAGS",
    "DURATION_IN",
    "DURATION_OUT",
    "MIN_TTL",
    "MAX_TTL",
    "LONGEST_FLOW_PKT",
    "SHORTEST_FLOW_PKT",
    "MIN_IP_PKT_LEN",
    "MAX_IP_PKT_LEN",
    "SRC_TO_DST_SECOND_BYTES",
    "DST_TO_SRC_SECOND_BYTES",
    "RETRANSMITTED_IN_BYTES",
    "RETRANSMITTED_IN_PKTS",
    "RETRANSMITTED_OUT_BYTES",
    "RETRANSMITTED_OUT_PKTS",
    "SRC_TO_DST_AVG_THROUGHPUT",
    "DST_TO_SRC_AVG_THROUGHPUT",
    "NUM_PKTS_UP_TO_128_BYTES",
    "NUM_PKTS_128_TO_256_BYTES",
    "NUM_PKTS_256_TO_512_BYTES",
    "NUM_PKTS_512_TO_1024_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES",
    "TCP_WIN_MAX_IN",
    "TCP_WIN_MAX_OUT",
    "ICMP_TYPE",
    "ICMP_IPV4_TYPE",
    "DNS_QUERY_ID",
    "DNS_QUERY_TYPE",
    "DNS_TTL_ANSWER",
    "FTP_COMMAND_RET_CODE",
]

TARGET_COLUMNS = ["Label", "Attack"]
CATEGORICAL_COLUMNS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Attack"]


def configure_pandas_and_seeds(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if hasattr(pd.options.mode, "copy_on_write"):
        pd.options.mode.copy_on_write = True


def _downcast_series(series: pd.Series, col_name: str) -> pd.Series:
    if col_name in CATEGORICAL_COLUMNS:
        return series.astype("category")

    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        series = pd.to_numeric(series, errors="raise")

    if pd.api.types.is_integer_dtype(series.dtype):
        if series.isna().any():
            return series
        c_min = int(series.min())
        c_max = int(series.max())
        i16 = np.iinfo(np.int16)
        i32 = np.iinfo(np.int32)
        if c_min >= i16.min and c_max <= i16.max:
            return series.astype(np.int16)
        if c_min >= i32.min and c_max <= i32.max:
            return series.astype(np.int32)
        return series.astype(np.int64)

    if pd.api.types.is_float_dtype(series.dtype):
        arr = series.to_numpy(dtype=np.float64, na_value=np.nan)
        finite_vals = arr[np.isfinite(arr)]
        f32_max = float(np.finfo(np.float32).max)
        if finite_vals.size == 0 or (
            float(finite_vals.min()) >= -f32_max and float(finite_vals.max()) <= f32_max
        ):
            return series.astype(np.float32)
        return series.astype(np.float64)

    return series


def downcast_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result_data = {}
    for raw_col in df.columns:
        clean_col = str(raw_col).strip()
        result_data[clean_col] = _downcast_series(df[raw_col], clean_col)
    return pd.DataFrame(result_data)


def _read_raw_csv(csv_path: str) -> pd.DataFrame:
    cat_dtype_map = {col: "category" for col in CATEGORICAL_COLUMNS}
    try:
        return pd.read_csv(csv_path, dtype=cat_dtype_map, engine="pyarrow")
    except Exception:
        obj_dtype_map = {col: "object" for col in CATEGORICAL_COLUMNS}
        chunks = []
        reader = pd.read_csv(
            csv_path,
            dtype=obj_dtype_map,
            chunksize=2_000_000,
            low_memory=False,
        )
        for chunk in reader:
            chunks.append(chunk)
        combined = pd.concat(chunks, ignore_index=True)
        del chunks
        gc.collect()
        return combined


def load_or_create_raw_parquet(
    csv_path: str = RAW_CSV_PATH,
    parquet_path: str = RAW_PARQUET_PATH,
    columns: list[str] | None = None,
) -> pd.DataFrame:
    parent_dir = os.path.dirname(parquet_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)

    if not os.path.isfile(parquet_path):
        if not os.path.isfile(csv_path):
            raise FileNotFoundError(csv_path)
        raw_df = _read_raw_csv(csv_path)
        downcast_df = downcast_dataframe(raw_df)
        del raw_df
        gc.collect()
        tmp_path = parquet_path + ".tmp"
        downcast_df.to_parquet(
            tmp_path,
            engine="pyarrow",
            compression="snappy",
            index=False,
        )
        os.replace(tmp_path, parquet_path)
        del downcast_df
        gc.collect()

    return pd.read_parquet(parquet_path, columns=columns, engine="pyarrow")


def _to_json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_to_json_safe(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return val
    if obj is None or isinstance(obj, str):
        return obj
    if pd.isna(obj):
        return None
    return str(obj)


def save_json_artifact(payload: dict, output_path: str) -> None:
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    safe_payload = _to_json_safe(payload)
    tmp_path = output_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(safe_payload, handle, indent=2, allow_nan=False)
    os.replace(tmp_path, output_path)
    assert os.path.isfile(output_path)
    assert os.path.getsize(output_path) > 0


def save_parquet_artifact(df: pd.DataFrame, output_path: str) -> None:
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = output_path + ".tmp.parquet"
    df.to_parquet(
        tmp_path,
        engine="pyarrow",
        compression="snappy",
        index=False,
    )
    os.replace(tmp_path, output_path)
    assert os.path.isfile(output_path)
    assert os.path.getsize(output_path) > 0


def save_joblib_artifact(obj, output_path: str) -> None:
    parent_dir = os.path.dirname(output_path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)
    tmp_path = output_path + ".tmp.joblib"
    joblib.dump(obj, tmp_path, compress=3)
    os.replace(tmp_path, output_path)
    assert os.path.isfile(output_path)
    assert os.path.getsize(output_path) > 0
