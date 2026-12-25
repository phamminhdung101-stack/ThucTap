"""
train_model.py — Huấn luyện, đánh giá và quản lý các mô hình dự đoán giá nhà.

Cải tiến v2:
- Đọc dataset.csv 1 lần duy nhất với usecols (nhanh & tiết kiệm RAM).
- Loại bỏ tin trùng lặp theo tập đặc trưng lõi (tránh data leakage giữa train/test).
- Làm sạch ngoại lai vật lý (rooms, toilets, floors, frontage, road_width, price_per_m2).
- Bổ sung đặc trưng vị trí quan trọng: district, district_ward (khắc phục trùng tên phường
  giữa các quận), street_clean (mã hóa tần suất), property_type, direction, log_area, floors,
  frontage, road_width.
- Khởi tạo & lưu trữ ĐÚNG thuật toán được chọn: linear_regression, random_forest, gradient_boosting.
- Không có data leakage: toàn bộ Imputer, Scaler, OneHotEncoder nằm trong sklearn Pipeline.
- Lưu trữ rõ ràng vào models/registry/<model_id>.pkl và cập nhật models/model_registry.json.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.location_service import (
    normalize_city,
    normalize_district,
    normalize_ward,
    normalize_direction,
    clear_location_cache,
)
from backend.model_registry import (
    REGISTRY_DIR,
    LEGACY_MODEL_PATH,
    REPORT_PATH,
    get_algorithm_display,
    register_model,
    write_model_report_from_entry,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR        = Path(__file__).resolve().parent.parent
DATASET_PATH    = ROOT_DIR / "database" / "dataset.csv"
MODEL_PATH      = LEGACY_MODEL_PATH
COMPARISON_PATH = ROOT_DIR / "models" / "model_comparison.csv"

CATEGORICAL_FEATS = ["location", "district", "district_ward", "property_type", "street_clean", "direction"]
NUMERIC_FEATS     = ["log_area", "rooms", "toilets", "floors", "frontage", "road_width"]
FEATURE_COLUMNS   = CATEGORICAL_FEATS + NUMERIC_FEATS

READ_COLS = [
    "title", "property_type_name", "price", "area",
    "location", "ward", "district_name", "district",
    "street_name", "rooms", "toilets", "floor_count",
    "frontage_width", "road_width", "house_direction", "published_at",
]

RENT_PATTERN = (
    r"cho thuê|cần thuê|tìm thuê|thuê nhà|thuê nguyên căn|"
    r"\bcho thue\b|\bcan thue\b|\btim thue\b|\bthue nha\b|"
    r"/tháng|/thang|mỗi tháng|moi thang|per month"
)

SUPPORTED_ALGORITHMS = ("linear_regression", "random_forest", "gradient_boosting", "ridge")


def _map_unique(series: pd.Series, fn) -> pd.Series:
    uniques = series.dropna().astype(str).unique()
    mapping = {v: fn(v) for v in uniques}
    out = series.astype(str).map(mapping).fillna("")
    out.loc[series.isna()] = ""
    return out


def load_dataset(usecols: list[str] | None = None) -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy dataset: {DATASET_PATH}")
    if usecols is None:
        header = list(pd.read_csv(DATASET_PATH, nrows=0).columns)
        usecols = [c for c in READ_COLS if c in header]
    return pd.read_csv(DATASET_PATH, usecols=usecols, low_memory=False)


def clean_dataset(df: pd.DataFrame, mode: str = "sale") -> tuple[pd.DataFrame, dict[str, int]]:
    """Chuẩn hóa, loại trùng và làm sạch ngoại lai vật lý trên dataset thực tế."""
    df = df.copy()
    original_rows = len(df)

    # Alias cột
    if "location" not in df.columns and "province_name" in df.columns:
        df["location"] = df["province_name"]
    if "ward" not in df.columns and "ward_name" in df.columns:
        df["ward"] = df["ward_name"]
    if "district" not in df.columns:
        df["district"] = df["district_name"] if "district_name" in df.columns else ""
    if "rooms" not in df.columns and "bedroom_count" in df.columns:
        df["rooms"] = df["bedroom_count"]
    if "toilets" not in df.columns and "bathroom_count" in df.columns:
        df["toilets"] = df["bathroom_count"]
    if "title" not in df.columns:
        df["title"] = ""

    # Chuẩn hóa địa điểm (nhanh theo tập unique)
    df["location"] = _map_unique(df["location"], normalize_city)
    df["ward"] = _map_unique(df["ward"], normalize_ward)
    df["district"] = _map_unique(df["district"], lambda d: normalize_district(d, "Tp Hồ Chí Minh"))

    if "street_name" in df.columns:
        df["street_clean"] = df["street_name"].fillna("").astype(str).str.strip().str.lower()
    else:
        df["street_clean"] = ""

    if "property_type_name" in df.columns:
        df["property_type"] = df["property_type_name"].fillna("Nhà").astype(str).str.strip()
    else:
        df["property_type"] = "Nhà"

    if "house_direction" in df.columns:
        df["direction"] = _map_unique(df["house_direction"], normalize_direction)
    else:
        df["direction"] = ""

    # Lọc địa điểm hợp lệ
    df = df[(df["location"] != "") & (df["ward"] != "")].copy()

    # Giá & diện tích
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")
    df = df.dropna(subset=["price", "area"])
    df = df[(df["price"] > 0) & (df["area"] > 0)].copy()

    title_lower = df["title"].fillna("").astype(str).str.lower()
    rental_title = title_lower.str.contains(RENT_PATTERN, regex=True, na=False)

    if mode == "sale":
        df = df.loc[~rental_title].copy()
        df = df[(df["price"] >= 100_000_000) & (df["price"] <= 500_000_000_000)]
        df = df[(df["area"] >= 10) & (df["area"] <= 2_000)]
        df["price_per_m2"] = df["price"] / df["area"]
        df = df[df["price_per_m2"].between(5_000_000, 1_500_000_000)]
    elif mode == "rent":
        df = df[(df["price"] >= 500_000) & (df["price"] < 100_000_000)]
        df = df[(df["area"] >= 10) & (df["area"] <= 1_000)]
        df["price_per_m2"] = df["price"] / df["area"]
    else:
        df = df[(df["price"] >= 500_000) & (df["price"] <= 500_000_000_000)]
        df = df[(df["area"] >= 10) & (df["area"] <= 2_000)]
        df["price_per_m2"] = df["price"] / df["area"]

    # Loại trùng lặp theo đặc trưng lõi (tránh đăng lại nhiều lần làm rò rỉ train/test)
    before_dedup = len(df)
    dedup_subset = [
        c for c in [
            "location", "district", "ward", "street_clean",
            "price", "area", "rooms", "toilets", "floor_count",
        ] if c in df.columns
    ]
    df = df.drop_duplicates(subset=dedup_subset).copy()
    duplicates_removed = before_dedup - len(df)

    # Loại ngoại lai đuôi trên log(price_per_m2) (0.5% mỗi phía)
    if len(df) >= 100:
        log_ppm = np.log(df["price_per_m2"])
        lo, hi = log_ppm.quantile([0.005, 0.995])
        df = df[log_ppm.between(lo, hi)].copy()

    # Chuẩn hóa đặc trưng số & loại giá trị phi vật lý (để SimpleImputer trong Pipeline điền median)
    df["floors"] = pd.to_numeric(df["floor_count"], errors="coerce") if "floor_count" in df.columns else np.nan
    df["frontage"] = pd.to_numeric(df["frontage_width"], errors="coerce") if "frontage_width" in df.columns else np.nan
    df["road_width"] = pd.to_numeric(df["road_width"], errors="coerce") if "road_width" in df.columns else np.nan
    df["rooms"] = pd.to_numeric(df["rooms"], errors="coerce")
    df["toilets"] = pd.to_numeric(df["toilets"], errors="coerce")

    for col, lo_v, hi_v in [
        ("rooms", 0, 30),
        ("toilets", 0, 30),
        ("floors", 1, 30),
        ("frontage", 1.0, 50.0),
        ("road_width", 0.5, 60.0),
    ]:
        df.loc[(df[col] < lo_v) | (df[col] > hi_v), col] = np.nan

    # Feature engineering
    df["district_ward"] = df["district"] + "::" + df["ward"]
    df["log_area"] = np.log(df["area"].to_numpy())

    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

    meta = {
        "original_rows": int(original_rows),
        "cleaned_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
    }
    return df.reset_index(drop=True), meta


def clean_and_split(df_raw: pd.DataFrame, mode: str = "sale") -> pd.DataFrame:
    """Alias tương thích ngược."""
    cleaned, _ = clean_dataset(df_raw, mode=mode)
    return cleaned


def _build_location_metadata(df_clean: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Xây dựng catalog city->wards, city->district->wards và ward->districts từ dữ liệu sạch."""
    location_catalog: dict[str, set[str]] = {}
    district_ward_catalog: dict[str, dict[str, set[str]]] = {}
    ward_to_districts: dict[str, dict[str, set[str]]] = {}

    unique_loc = df_clean[["location", "district", "ward"]].drop_duplicates()
    for _, row in unique_loc.iterrows():
        c = str(row["location"]).strip()
        d = str(row["district"]).strip()
        w = str(row["ward"]).strip()
        if not c or not w:
            continue
        location_catalog.setdefault(c, set()).add(w)
        if d:
            district_ward_catalog.setdefault(c, {}).setdefault(d, set()).add(w)
            ward_to_districts.setdefault(c, {}).setdefault(w, set()).add(d)

    sorted_loc = {c: sorted(ws) for c, ws in sorted(location_catalog.items())}
    sorted_dw = {
        c: {d: sorted(ws) for d, ws in sorted(dm.items())}
        for c, dm in sorted(district_ward_catalog.items())
    }
    sorted_w2d = {
        c: {w: sorted(ds) for w, ds in sorted(wm.items())}
        for c, wm in sorted(ward_to_districts.items())
    }
    return sorted_loc, sorted_dw, sorted_w2d


def get_estimator(
    algorithm: str,
    n_estimators: int = 200,
    max_depth: int = 10,
    learning_rate: float = 0.08,
    min_samples_split: int = 10,
    min_samples_leaf: int = 4,
):
    """Khởi tạo ĐÚNG estimator theo thuật toán quản trị viên chọn. Không silent fallback."""
    alg = str(algorithm or "").strip().lower()
    if alg == "linear_regression":
        return LinearRegression(), {}
    elif alg == "ridge":
        return Ridge(alpha=10.0), {"alpha": 10.0}
    elif alg == "random_forest":
        params = {
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth) if int(max_depth) < 30 else None,
            "min_samples_split": max(2, int(min_samples_split)),
            "min_samples_leaf": max(1, int(min_samples_leaf)),
            "random_state": 42,
            "n_jobs": -1,
        }
        return RandomForestRegressor(**params), {k: v for k, v in params.items() if k not in ("n_jobs",)}
    elif alg == "gradient_boosting":
        params = {
            "n_estimators": int(n_estimators),
            "max_depth": max(2, min(12, int(max_depth))),
            "learning_rate": float(learning_rate),
            "min_samples_split": max(2, int(min_samples_split)),
            "min_samples_leaf": max(1, int(min_samples_leaf)),
            "subsample": 0.8,
            "random_state": 42,
        }
        return GradientBoostingRegressor(**params), params
    else:
        raise ValueError(
            f"Thuật toán '{algorithm}' không được hỗ trợ. "
            f"Chọn một trong: {', '.join(SUPPORTED_ALGORITHMS)}."
        )


def build_pipeline(estimator, min_frequency: int = 50) -> Pipeline:
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    preprocessor = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency, sparse_output=True), CATEGORICAL_FEATS),
        ("num", num_pipeline, NUMERIC_FEATS),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def _split_train_test(df: pd.DataFrame, test_size: float):
    if "published_at" in df.columns:
        dates = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
        valid = dates.notna()
        if valid.sum() >= 50:
            ordered = df.assign(_date=dates).sort_values("_date", na_position="first")
            split_at = max(1, min(len(ordered) - 1, int(len(ordered) * (1 - test_size))))
            return (
                ordered.iloc[:split_at].drop(columns=["_date"]),
                ordered.iloc[split_at:].drop(columns=["_date"]),
                "time",
            )
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    return train_df, test_df, "random"


def validate_model_bundle(bundle: dict) -> None:
    required_keys = {"model", "feats", "algorithm", "mode", "accuracy"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError("Gói mô hình không đúng cấu trúc.")
    model = bundle["model"]
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Gói mô hình không chứa bộ dự đoán hợp lệ.")
    sample = pd.DataFrame([{
        "location": "Tp Hồ Chí Minh",
        "district": "",
        "district_ward": "::",
        "property_type": "Nhà",
        "street_clean": "",
        "direction": "",
        "log_area": float(np.log(80.0)),
        "rooms": 3.0,
        "toilets": 2.0,
        "floors": 2.0,
        "frontage": np.nan,
        "road_width": np.nan,
    }]) if bundle.get("model_version") == 2 else pd.DataFrame([{
        "location": "unknown", "ward": "unknown", "rooms": 0.0, "toilets": 0.0,
    }])
    pred = model.predict(sample)
    if len(pred) != 1 or not np.isfinite(pred[0]):
        raise ValueError("Mô hình không vượt qua kiểm thử dự đoán mẫu.")


def _save_bundle_atomic(bundle: dict, target_path: Path, location_catalog: dict | None = None) -> None:
    target_path = Path(target_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target_path.name}.", suffix=".tmp", dir=target_path.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        joblib.dump(bundle, tmp_path)
        validate_model_bundle(joblib.load(tmp_path))
        os.replace(tmp_path, target_path)
        tmp_path = None
        if location_catalog:
            cat_target = ROOT_DIR / "models" / "location_catalog.json"
            cat_fd, cat_tmp = tempfile.mkstemp(prefix=".location_catalog.", suffix=".tmp", dir=cat_target.parent)
            os.close(cat_fd)
            Path(cat_tmp).write_text(json.dumps(location_catalog, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(cat_tmp, cat_target)
            clear_location_cache()
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _evaluate_predictions(y_true_log, y_pred_log, y_true_price):
    y_pred_price = np.exp(np.clip(y_pred_log, 10.0, 29.0))
    mae = float(mean_absolute_error(y_true_price, y_pred_price))
    rmse = float(mean_squared_error(y_true_price, y_pred_price) ** 0.5)
    r2_price = float(r2_score(y_true_price, y_pred_price))
    r2_log = float(r2_score(y_true_log, y_pred_log))
    return mae, rmse, r2_price, r2_log


def train(
    algorithm: str = "gradient_boosting",
    test_size: float = 0.2,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.08,
    min_samples_split: int = 10,
    min_samples_leaf: int = 4,
    mode: str = "sale",
    set_active: bool = True,
    min_frequency: int = 50,
    max_train_samples: int = 0,
) -> dict[str, Any]:
    """Đánh giá trên holdout theo thời gian, sau đó lưu mô hình vào Model Registry."""
    t_start = time.time()
    alg = str(algorithm or "").strip().lower()
    if alg not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Thuật toán '{algorithm}' không được hỗ trợ.")

    df_raw = load_dataset()
    df_clean, clean_meta = clean_dataset(df_raw, mode=mode)
    n_raw = clean_meta["original_rows"]
    n_clean = clean_meta["cleaned_rows"]
    n_dupes = clean_meta["duplicates_removed"]
    print(f"[train] {alg} | Raw: {n_raw:,} -> Clean ({mode}): {n_clean:,} (removed {n_dupes:,} dupes)")

    if n_clean < 50:
        raise ValueError(f"Dữ liệu sau làm sạch chỉ còn {n_clean} dòng; cần ít nhất 50 dòng.")

    train_df, test_df, split_method = _split_train_test(df_clean, test_size)
    if max_train_samples and len(train_df) > max_train_samples:
        train_eval_df = train_df.sample(n=max_train_samples, random_state=42)
    else:
        train_eval_df = train_df

    X_train = train_eval_df[FEATURE_COLUMNS]
    y_train_log = np.log(train_eval_df["price"].to_numpy())
    y_train_price = train_eval_df["price"].to_numpy()

    X_test = test_df[FEATURE_COLUMNS]
    y_test_log = np.log(test_df["price"].to_numpy())
    y_test_price = test_df["price"].to_numpy()

    estimator, used_params = get_estimator(
        alg,
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        min_samples_split=min_samples_split,
        min_samples_leaf=min_samples_leaf,
    )
    eval_pipeline = build_pipeline(estimator, min_frequency=min_frequency)
    print(f"[train] Fitting {alg} params={used_params} on {len(X_train):,} samples; test={len(X_test):,} ({split_method})...")
    eval_pipeline.fit(X_train, y_train_log)

    y_pred_test_log = eval_pipeline.predict(X_test)
    y_pred_train_log = eval_pipeline.predict(X_train)

    mae_price, rmse_price, r2_price, r2_log = _evaluate_predictions(y_test_log, y_pred_test_log, y_test_price)
    _, _, _, train_r2_log = _evaluate_predictions(y_train_log, y_pred_train_log, y_train_price)
    accuracy = round(max(0.0, min(r2_log, 1.0)) * 100, 1)

    location_catalog, district_ward_catalog, ward_to_districts = _build_location_metadata(df_clean)

    # Fit mô hình cuối cùng trên toàn bộ train_eval hoặc toàn bộ clean data (không leak vào báo cáo đánh giá!)
    # Để giữ độ trung thực và tránh chậm gấp đôi trên 500k dòng, có thể lưu eval_pipeline khi đã train đủ >=80% dữ liệu.
    if max_train_samples and len(df_clean) > max_train_samples:
        final_pipeline = eval_pipeline
    else:
        final_estimator, _ = get_estimator(
            alg,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
        )
        final_pipeline = build_pipeline(final_estimator, min_frequency=min_frequency)
        final_pipeline.fit(df_clean[FEATURE_COLUMNS], np.log(df_clean["price"].to_numpy()))

    trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    model_id = f"{alg}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    duration_sec = round(time.time() - t_start, 2)

    metrics = {
        "mae": round(mae_price, 0),
        "rmse": round(rmse_price, 0),
        "r2_price": round(r2_price, 4),
        "r2_log": round(r2_log, 4),
        "train_r2_log": round(train_r2_log, 4),
        "accuracy": accuracy,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "original_rows": int(n_raw),
        "cleaned_rows": int(n_clean),
        "duplicates_removed": int(n_dupes),
        "test_size": float(test_size),
        "split_method": split_method,
    }

    bundle = {
        "model_version": 2,
        "model_id": model_id,
        "model": final_pipeline,
        "feats": FEATURE_COLUMNS,
        "categorical_feats": CATEGORICAL_FEATS,
        "numeric_feats": NUMERIC_FEATS,
        "algorithm": alg,
        "algorithm_display": get_algorithm_display(alg),
        "params": used_params,
        "mode": mode,
        "accuracy": accuracy,
        "metrics": metrics,
        "location_catalog": location_catalog,
        "district_ward_catalog": district_ward_catalog,
        "ward_to_districts": ward_to_districts,
        "trained_at": trained_at,
        "train_duration_sec": duration_sec,
        "training_region": f"{len(location_catalog)} Tỉnh/TP ({sum(len(d) for d in district_ward_catalog.values())} Quận/Huyện)",
        "training_rows": int(n_clean),
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "joblib_version": joblib.__version__,
        "python_version": platform.python_version(),
        "slope": -0.15,   # Giữ tương thích hiển thị legacy
        "intercept": 19.0,
    }

    model_file = REGISTRY_DIR / f"{model_id}.pkl"
    _save_bundle_atomic(bundle, model_file, location_catalog if set_active else None)

    entry = register_model(
        model_id=model_id,
        file_path=model_file,
        metadata={
            "algorithm": alg,
            "mode": mode,
            "params": used_params,
            "trained_at": trained_at,
            "train_duration_sec": duration_sec,
            "metrics": metrics,
            "features": FEATURE_COLUMNS,
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "python_version": platform.python_version(),
            "training_region": bundle["training_region"],
        },
        set_active=set_active,
    )

    if set_active:
        write_model_report_from_entry(entry)

    print(
        f"[DONE] {model_id} ({duration_sec}s) | R2_log_tr={train_r2_log:.4f} | "
        f"R2_log_te={r2_log:.4f} | R2_price={r2_price:.4f} | "
        f"MAE={mae_price/1e6:,.1f}M | RMSE={rmse_price/1e6:,.1f}M"
    )
    return {
        "model_id": model_id,
        "algorithm": alg,
        "algorithm_display": get_algorithm_display(alg),
        "mode": mode,
        "r2": round(r2_log, 4),
        "r2_price": round(r2_price, 4),
        "train_r2_log": round(train_r2_log, 4),
        "mae": round(mae_price, 0),
        "rmse": round(rmse_price, 0),
        "accuracy": accuracy,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "original_rows": int(n_raw),
        "cleaned_rows": int(n_clean),
        "duplicates_removed": int(n_dupes),
        "trained_at": trained_at,
        "train_duration_sec": duration_sec,
        "params": used_params,
        "evaluation_split": split_method,
        "location_catalog": location_catalog,
    }


def compare_models(
    test_size: float = 0.2,
    mode: str = "sale",
    output_path: Path = COMPARISON_PATH,
    max_train_samples: int = 0,
    save_to_registry: bool = False,
) -> pd.DataFrame:
    """So sánh công bằng Linear Regression, Random Forest và Gradient Boosting trên cùng tập kiểm tra."""
    df_raw = load_dataset()
    df_clean, clean_meta = clean_dataset(df_raw, mode=mode)
    print(f"[compare] Raw: {clean_meta['original_rows']:,} -> Clean ({mode}): {clean_meta['cleaned_rows']:,}")

    train_df, test_df, split_method = _split_train_test(df_clean, test_size)
    if max_train_samples and len(train_df) > max_train_samples:
        train_eval = train_df.sample(n=max_train_samples, random_state=42)
    else:
        train_eval = train_df

    X_train = train_eval[FEATURE_COLUMNS]
    y_train_log = np.log(train_eval["price"].to_numpy())
    y_train_price = train_eval["price"].to_numpy()

    X_test = test_df[FEATURE_COLUMNS]
    y_test_log = np.log(test_df["price"].to_numpy())
    y_test_price = test_df["price"].to_numpy()

    configs = [
        ("linear_regression", {}),
        ("random_forest", {"n_estimators": 100, "max_depth": 18, "min_samples_split": 10, "min_samples_leaf": 4}),
        ("gradient_boosting", {"n_estimators": 200, "max_depth": 6, "learning_rate": 0.1, "min_samples_split": 20, "min_samples_leaf": 8}),
    ]

    results = []
    for alg, kw in configs:
        ts = time.time()
        est, used_params = get_estimator(alg, **kw)
        pipe = build_pipeline(est, min_frequency=50)
        print(f"[compare] Training {alg} ({used_params}) on {len(X_train):,} samples...")
        pipe.fit(X_train, y_train_log)
        y_pred_te = pipe.predict(X_test)
        y_pred_tr = pipe.predict(X_train)
        mae, rmse, r2_p, r2_l = _evaluate_predictions(y_test_log, y_pred_te, y_test_price)
        _, _, _, r2_l_tr = _evaluate_predictions(y_train_log, y_pred_tr, y_train_price)
        dt = round(time.time() - ts, 1)
        print(f"  -> {alg:20s} ({dt:5.1f}s) | R2_log_tr={r2_l_tr:.4f} R2_log_te={r2_l:.4f} R2_price={r2_p:.4f} | MAE={mae/1e6:,.1f}M | RMSE={rmse/1e6:,.1f}M")
        results.append({
            "algorithm": alg,
            "mae": mae,
            "rmse": rmse,
            "r2": r2_p,
            "r2_log": r2_l,
            "train_r2_log": r2_l_tr,
            "train_rows": len(X_train),
            "test_rows": len(X_test),
            "split_method": split_method,
            "train_sec": dt,
        })

    comparison = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[compare] Saved comparison to {output_path}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=["linear_regression", "random_forest", "gradient_boosting"],
        default="gradient_boosting",
    )
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--max-depth", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=0.08)
    parser.add_argument("--min-samples-split", type=int, default=10)
    parser.add_argument("--min-samples-leaf", type=int, default=4)
    parser.add_argument("--mode", choices=["sale", "rent", "all"], default="sale")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--compare-only", action="store_true")
    parser.add_argument("--skip-compare", action="store_true")
    args = parser.parse_args()

    if args.compare_only:
        compare_models(mode=args.mode, max_train_samples=args.max_train_samples)
    else:
        if not args.skip_compare:
            compare_models(mode=args.mode, max_train_samples=args.max_train_samples)
        train(
            algorithm=args.algorithm,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            min_samples_split=args.min_samples_split,
            min_samples_leaf=args.min_samples_leaf,
            mode=args.mode,
            max_train_samples=args.max_train_samples,
        )
