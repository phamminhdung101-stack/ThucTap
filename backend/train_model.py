"""
train_model.py — Huấn luyện, đánh giá và tối ưu mô hình dự đoán giá nhà (Pipeline v3).

Cải tiến v3 (khắc phục triệt để lỗi dự đoán giá thấp hơn thực tế):
- Đọc trực tiếp từ 1 file dataset duy nhất: database/dataset.csv (không tạo dataset phụ).
- Feature Engineering không rò rỉ dữ liệu (dùng chung helper add_engineered_features với predict.py):
  + Tách khóa phân cấp địa lý: location, district_key, district_ward, district_street, street_clean.
  + Đặc trưng tương tác vật lý: log_area, area, log_est_floor_area, total_rooms, area_per_room,
    frontage_ratio, is_big_road.
- Mã hóa TargetEncoder có cross-validation nội bộ (KFold shuffle=True) — giữ trọn tín hiệu của
  toàn bộ >2,300 tuyến đường và 700+ phường/xã thay vì làm mất 69% tên đường bởi OHE min_frequency=50.
- Xử lý độ lệch phải của giá (skew = 4.13) bằng biến đổi log1p(price) + hiệu chỉnh sai lệch
  Jensen (Duan's smearing factor) ước lượng CHẶT CHẼ trên tập Validation nội bộ (không chạm Test!).
- Giữ đầy đủ 3 thuật toán: linear_regression (Ridge hybrid ổn định đa cộng tuyến),
  random_forest (RandomForestRegressor với max_depth mặc định 18),
  gradient_boosting (HistGradientBoostingRegressor hỗ trợ NaN gốc, nhanh ~50x).
- Báo cáo đầy đủ: MAE, RMSE, R², R²_log, MAPE, sMAPE, Mean Bias %, tỷ lệ dự đoán thấp/cao,
  và sai số theo từng phân khúc giá / tỉnh thành.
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
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from backend.location_service import (
    normalize_city,
    normalize_district,
    normalize_ward,
    normalize_direction,
    clear_location_cache,
)
from backend.dataset_cache import invalidate_dataset_cache, build_dataset_cache
from backend.model_registry import (
    REGISTRY_DIR,
    LEGACY_MODEL_PATH,
    REPORT_PATH,
    get_algorithm_display,
    register_model,
    record_training_failure,
    write_model_report_from_entry,
)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

ROOT_DIR        = Path(__file__).resolve().parent.parent
DATASET_PATH    = ROOT_DIR / "database" / "dataset.csv"
MODEL_PATH      = LEGACY_MODEL_PATH
COMPARISON_PATH = ROOT_DIR / "models" / "model_comparison.csv"

# Feature columns v3 (shared single source of truth with predict.py)
TE_FEATS    = ["location", "district_key", "district_ward", "district_street", "street_clean"]
OHE_FEATS   = ["location", "property_type", "direction"]
NUMERIC_FEATS = [
    "log_area", "area", "rooms", "toilets", "floors", "frontage", "road_width",
    "log_est_floor_area", "total_rooms", "area_per_room", "frontage_ratio", "is_big_road",
]
FEATURE_COLUMNS = list(dict.fromkeys(TE_FEATS + OHE_FEATS + NUMERIC_FEATS))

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


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Tạo bộ đặc trưng v3 (không dùng biến mục tiêu, dùng chung cho cả train và predict)."""
    out = df.copy()
    loc = out["location"].fillna("").astype(str)
    dist = out["district"].fillna("").astype(str)
    ward = out["ward"].fillna("").astype(str) if "ward" in out.columns else pd.Series("", index=out.index)
    street = out["street_clean"].fillna("").astype(str)

    out["district_key"] = loc + "::" + dist
    out["district_ward"] = loc + "::" + dist + "::" + ward
    out["district_street"] = loc + "::" + dist + "::" + street

    area_arr = pd.to_numeric(out["area"], errors="coerce").to_numpy(dtype=float)
    area_safe = np.maximum(np.nan_to_num(area_arr, nan=1.0), 1.0)
    out["log_area"] = np.log(area_safe)

    floors_num = pd.to_numeric(out["floors"], errors="coerce") if "floors" in out.columns else pd.Series(np.nan, index=out.index)
    rooms_num = pd.to_numeric(out["rooms"], errors="coerce") if "rooms" in out.columns else pd.Series(np.nan, index=out.index)
    toilets_num = pd.to_numeric(out["toilets"], errors="coerce") if "toilets" in out.columns else pd.Series(np.nan, index=out.index)
    frontage_num = pd.to_numeric(out["frontage"], errors="coerce") if "frontage" in out.columns else pd.Series(np.nan, index=out.index)
    road_num = pd.to_numeric(out["road_width"], errors="coerce") if "road_width" in out.columns else pd.Series(np.nan, index=out.index)

    floors_fill = np.maximum(floors_num.fillna(1.0).to_numpy(dtype=float), 1.0)
    out["log_est_floor_area"] = np.log(np.maximum(area_safe * floors_fill, 1.0))
    out["total_rooms"] = rooms_num + toilets_num
    out["area_per_room"] = np.where(rooms_num.notna(), area_safe / np.maximum(rooms_num.fillna(1.0).to_numpy(dtype=float), 1.0), np.nan)
    out["frontage_ratio"] = np.where(frontage_num.notna(), frontage_num.to_numpy(dtype=float) / np.sqrt(area_safe), np.nan)
    out["is_big_road"] = np.where(road_num.notna(), (road_num.to_numpy(dtype=float) >= 8.0).astype(float), np.nan)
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

    # Chuẩn hóa địa điểm theo từng tỉnh/thành phố
    df["location"] = _map_unique(df["location"], normalize_city)
    df["ward"] = _map_unique(df["ward"], normalize_ward)
    raw_dist = df["district"].fillna("").astype(str)
    pair_df = pd.DataFrame({"c": df["location"], "d": raw_dist}).drop_duplicates()
    pair_map = {(c, d): normalize_district(d, c) for c, d in zip(pair_df["c"], pair_df["d"])}
    df["district"] = [pair_map.get((c, d), "") for c, d in zip(df["location"], raw_dist)]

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

    df = df[(df["location"] != "") & (df["ward"] != "")].copy()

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

    before_dedup = len(df)
    dedup_subset = [
        c for c in [
            "location", "district", "ward", "street_clean",
            "price", "area", "rooms", "toilets", "floor_count",
        ] if c in df.columns
    ]
    df = df.drop_duplicates(subset=dedup_subset).copy()
    duplicates_removed = before_dedup - len(df)

    # Cắt ngoại lai cực đoan theo từng tỉnh/TP (0.5%-99.5% log giá/m²), giữ nguyên nhà giá cao hợp lệ!
    if len(df) >= 100:
        keep_mask = pd.Series(False, index=df.index)
        for _, grp in df.groupby("location"):
            if len(grp) >= 50:
                lp = np.log(grp["price_per_m2"])
                lo, hi = lp.quantile([0.005, 0.995])
                keep_mask.loc[grp.index] = lp.between(lo, hi)
            else:
                keep_mask.loc[grp.index] = True
        df = df[keep_mask].copy()

    # Chuẩn hóa đặc trưng số & loại giá trị phi vật lý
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

    df = add_engineered_features(df)

    if "published_at" in df.columns:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce", utc=True)

    meta = {
        "original_rows": int(original_rows),
        "cleaned_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
    }
    return df.reset_index(drop=True), meta


def clean_and_split(df_raw: pd.DataFrame, mode: str = "sale") -> pd.DataFrame:
    cleaned, _ = clean_dataset(df_raw, mode=mode)
    return cleaned


def _build_location_metadata(df_clean: pd.DataFrame) -> tuple[dict, dict, dict]:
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
    n_estimators: int = 250,
    max_depth: int = 18,
    learning_rate: float = 0.05,
    min_samples_split: int = 8,
    min_samples_leaf: int = 25,
):
    """Khởi tạo ĐÚNG estimator theo thuật toán quản trị viên chọn."""
    alg = str(algorithm or "").strip().lower()
    if alg in ("linear_regression", "ridge"):
        # Ridge(alpha=5.0) giữ bản chất hồi quy tuyến tính đồng thời tránh nổ hệ số do đa cộng tuyến
        params = {"alpha": 5.0}
        return Ridge(alpha=5.0), params
    elif alg == "random_forest":
        depth = int(max_depth)
        params = {
            "n_estimators": max(20, int(n_estimators)),
            "max_depth": depth if depth < 30 else None,
            "min_samples_split": max(2, int(min_samples_split)),
            "min_samples_leaf": max(1, int(min_samples_leaf)),
            "max_features": 0.5,
            "random_state": 42,
            "n_jobs": -1,
        }
        return RandomForestRegressor(**params), {k: v for k, v in params.items() if k != "n_jobs"}
    elif alg == "gradient_boosting":
        # HistGradientBoostingRegressor: hỗ trợ NaN gốc, histogram nhanh ~50x, max_leaf_nodes linh hoạt
        depth = int(max_depth)
        max_leaves = 255 if depth >= 10 else max(31, min(255, 2 ** min(depth, 8) - 1))
        params = {
            "max_iter": max(100, int(n_estimators)),
            "learning_rate": float(learning_rate),
            "max_leaf_nodes": int(max_leaves),
            "min_samples_leaf": max(10, int(min_samples_leaf)),
            "l2_regularization": 3.0,
            "random_state": 42,
        }
        return HistGradientBoostingRegressor(**params), params
    else:
        raise ValueError(
            f"Thuật toán '{algorithm}' không được hỗ trợ. "
            f"Chọn một trong: {', '.join(SUPPORTED_ALGORITHMS)}."
        )


def build_pipeline(estimator, algorithm: str = "gradient_boosting") -> Pipeline:
    """Xây dựng Pipeline tiền xử lý + mô hình không rò rỉ dữ liệu."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    alg = str(algorithm or "").strip().lower()

    if alg in ("linear_regression", "ridge"):
        preprocessor = ColumnTransformer([
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=2, sparse_output=True),
             ["location", "district_key", "district_ward", "property_type", "direction"]),
            ("te", TargetEncoder(target_type="continuous", smooth="auto", cv=kf),
             ["district_street", "street_clean"]),
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATS),
        ])
    elif alg == "gradient_boosting":
        # HistGradientBoosting xử lý trực tiếp NaN mà không mất thông tin thiếu dữ liệu
        preprocessor = ColumnTransformer([
            ("te", TargetEncoder(target_type="continuous", smooth="auto", cv=kf), TE_FEATS),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=1, sparse_output=False), OHE_FEATS),
            ("num", "passthrough", NUMERIC_FEATS),
        ])
    else:
        preprocessor = ColumnTransformer([
            ("te", TargetEncoder(target_type="continuous", smooth="auto", cv=kf), TE_FEATS),
            ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=1, sparse_output=False), OHE_FEATS),
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
                ("scaler", StandardScaler()),
            ]), NUMERIC_FEATS),
        ])
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def _split_train_test(df: pd.DataFrame, test_size: float):
    if "published_at" in df.columns:
        dates = pd.to_datetime(df["published_at"], errors="coerce", utc=True)
        if dates.notna().sum() >= 50:
            work = df.assign(_date=dates)
            train_parts = []
            test_parts = []
            for _, grp in work.groupby("location", sort=False):
                ordered = grp.sort_values("_date", na_position="first")
                n = len(ordered)
                if n < 5:
                    train_parts.append(ordered)
                else:
                    split_at = max(1, min(n - 1, int(round(n * (1 - test_size)))))
                    train_parts.append(ordered.iloc[:split_at])
                    test_parts.append(ordered.iloc[split_at:])
            if train_parts and test_parts:
                train_df = pd.concat(train_parts, ignore_index=True).drop(columns=["_date"])
                test_df = pd.concat(test_parts, ignore_index=True).drop(columns=["_date"])
                return train_df, test_df, "time_by_city"
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    return train_df, test_df, "random"


def _sample_keep_small_cities(df_in: pd.DataFrame, max_samples: int) -> pd.DataFrame:
    if not max_samples or len(df_in) <= max_samples:
        return df_in
    city_counts = df_in["location"].value_counts()
    largest_city = city_counts.index[0]
    other_df = df_in[df_in["location"] != largest_city]
    large_df = df_in[df_in["location"] == largest_city]
    keep_large = max(1000, max_samples - len(other_df))
    if len(large_df) > keep_large:
        large_df = large_df.sample(n=keep_large, random_state=42)
    return pd.concat([other_df, large_df], ignore_index=True)


def _compute_smearing(y_val_log: np.ndarray, pred_val_log: np.ndarray) -> float:
    """Ước lượng hệ số hiệu chỉnh Jensen (Duan smearing) CHẶT CHẼ trên tập Validation nội bộ."""
    resid = np.clip(y_val_log - pred_val_log, -2.5, 2.5)
    smear = float(np.mean(np.exp(resid)))
    return float(np.clip(smear, 0.95, 1.25))


def _evaluate_full(y_true_price: np.ndarray, pred_price: np.ndarray, df_eval: pd.DataFrame | None = None) -> dict[str, Any]:
    y_true = np.asarray(y_true_price, dtype=float)
    y_pred = np.maximum(np.asarray(pred_price, dtype=float), 1.0)
    err = y_pred - y_true
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    r2_price = float(r2_score(y_true, y_pred))
    r2_log = float(r2_score(np.log1p(y_true), np.log1p(y_pred)))
    mape = float(np.mean(abs_err / y_true) * 100.0)
    smape = float(np.mean(abs_err / ((y_true + y_pred) / 2.0)) * 100.0)
    bias_pct = float((np.mean(y_pred) / np.mean(y_true) - 1.0) * 100.0)
    under_rate = float((y_pred < y_true).mean() * 100.0)
    over_rate = float((y_pred > y_true).mean() * 100.0)

    out: dict[str, Any] = {
        "mae": round(mae, 0),
        "rmse": round(rmse, 0),
        "r2_price": round(r2_price, 4),
        "r2_log": round(r2_log, 4),
        "mape": round(mape, 2),
        "smape": round(smape, 2),
        "bias_pct": round(bias_pct, 2),
        "underpredict_rate": round(under_rate, 1),
        "overpredict_rate": round(over_rate, 1),
    }

    if df_eval is not None:
        bins = [0, 3e9, 7e9, 15e9, 30e9, 60e9, 1e12]
        labels = ["<3 Tỷ", "3-7 Tỷ", "7-15 Tỷ", "15-30 Tỷ", "30-60 Tỷ", ">60 Tỷ"]
        segs = pd.cut(y_true, bins=bins, labels=labels)
        seg_metrics = []
        for lb in labels:
            m = (segs == lb)
            if m.sum() == 0:
                continue
            yt, yp = y_true[m], y_pred[m]
            seg_metrics.append({
                "segment": lb,
                "count": int(m.sum()),
                "actual_mean": round(float(yt.mean()), 0),
                "pred_mean": round(float(yp.mean()), 0),
                "bias_pct": round(float((yp.mean() / yt.mean() - 1.0) * 100.0), 1),
                "mape": round(float(np.mean(np.abs(yp - yt) / yt) * 100.0), 1),
                "under_rate": round(float((yp < yt).mean() * 100.0), 1),
            })
        out["segment_metrics"] = seg_metrics

    return out


def validate_model_bundle(bundle: dict) -> None:
    required_keys = {"model", "feats", "algorithm", "mode", "accuracy"}
    if not isinstance(bundle, dict) or not required_keys.issubset(bundle):
        raise ValueError("Gói mô hình không đúng cấu trúc.")
    model = bundle["model"]
    if not callable(getattr(model, "predict", None)):
        raise ValueError("Gói mô hình không chứa bộ dự đoán hợp lệ.")
    if bundle.get("model_version") == 3:
        sample = add_engineered_features(pd.DataFrame([{
            "location": "Tp Hồ Chí Minh",
            "district": "Quận 1",
            "ward": "Bến Nghé",
            "property_type": "Nhà",
            "street_clean": "",
            "direction": "",
            "area": 80.0,
            "rooms": 3.0,
            "toilets": 2.0,
            "floors": 2.0,
            "frontage": np.nan,
            "road_width": np.nan,
        }]))[FEATURE_COLUMNS]
    elif bundle.get("model_version") == 2:
        sample = pd.DataFrame([{
            "location": "Tp Hồ Chí Minh", "district": "", "district_ward": "::",
            "property_type": "Nhà", "street_clean": "", "direction": "",
            "log_area": float(np.log(80.0)), "rooms": 3.0, "toilets": 2.0,
            "floors": 2.0, "frontage": np.nan, "road_width": np.nan,
        }])
    else:
        sample = pd.DataFrame([{"location": "unknown", "ward": "unknown", "rooms": 0.0, "toilets": 0.0}])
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


def train(
    algorithm: str = "gradient_boosting",
    test_size: float = 0.2,
    n_estimators: int = 500,
    max_depth: int = 18,
    learning_rate: float = 0.05,
    min_samples_split: int = 8,
    min_samples_leaf: int = 20,
    mode: str = "sale",
    set_active: bool = True,
    max_train_samples: int = 0,
) -> dict[str, Any]:
    """Huấn luyện Pipeline v3 (log1p + TargetEncoder + Duan smearing từ Validation nội bộ)."""
    t_start = time.time()
    alg = str(algorithm or "").strip().lower()
    used_params: dict[str, Any] = {}
    try:
        if alg not in SUPPORTED_ALGORITHMS:
            raise ValueError(f"Thuật toán '{algorithm}' không được hỗ trợ.")

        df_raw = load_dataset()
        df_clean, clean_meta = clean_dataset(df_raw, mode=mode)
        n_raw = clean_meta["original_rows"]
        n_clean = clean_meta["cleaned_rows"]
        n_dupes = clean_meta["duplicates_removed"]
        n_cities = int(df_clean["location"].nunique())
        print(f"[train v3] {alg} | Raw: {n_raw:,} -> Clean ({mode}): {n_clean:,} ({n_cities} cities)")

        if n_clean < 50:
            raise ValueError(f"Dữ liệu sau làm sạch chỉ còn {n_clean} dòng; cần ít nhất 50 dòng.")

        # 1. Tách Test độc lập theo thời gian từng tỉnh/TP
        train_full_df, test_df, split_method = _split_train_test(df_clean, test_size)
        # 2. Tách Validation nội bộ (15% cuối của train_full) để ước lượng Duan smearing (KHÔNG chạm test!)
        tr_sub_df, val_df, _ = _split_train_test(train_full_df, 0.15)
        tr_eval_df = _sample_keep_small_cities(tr_sub_df, max_train_samples)

        X_tr = tr_eval_df[FEATURE_COLUMNS]
        y_tr_log = np.log1p(tr_eval_df["price"].to_numpy())

        X_val = val_df[FEATURE_COLUMNS]
        y_val_log = np.log1p(val_df["price"].to_numpy())

        X_test = test_df[FEATURE_COLUMNS]
        y_test_price = test_df["price"].to_numpy()

        est, used_params = get_estimator(
            alg,
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
        )
        eval_pipeline = build_pipeline(est, alg)
        print(f"[train v3] Fitting {alg} params={used_params} on {len(X_tr):,} (val={len(X_val):,}, test={len(X_test):,})...")
        eval_pipeline.fit(X_tr, y_tr_log)

        # Duan smearing estimated strictly on internal validation set
        pred_val_log = eval_pipeline.predict(X_val)
        smearing_factor = _compute_smearing(y_val_log, pred_val_log)

        pred_test_log = eval_pipeline.predict(X_test)
        pred_test_price = np.expm1(np.clip(pred_test_log, 10.0, 29.0)) * smearing_factor
        pred_train_log = eval_pipeline.predict(X_tr)
        train_r2_log = float(r2_score(y_tr_log, pred_train_log))

        eval_metrics = _evaluate_full(y_test_price, pred_test_price, test_df)
        eval_metrics_raw = _evaluate_full(y_test_price, np.expm1(np.clip(pred_test_log, 10.0, 29.0)))

        # Refit final production model on full train_full_df (sampled if max_train_samples set)
        if not max_train_samples or len(df_clean) <= max_train_samples:
            final_df = _sample_keep_small_cities(df_clean, max_train_samples)
            final_est, _ = get_estimator(
                alg,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
            )
            final_pipeline = build_pipeline(final_est, alg)
            final_pipeline.fit(final_df[FEATURE_COLUMNS], np.log1p(final_df["price"].to_numpy()))
        else:
            final_pipeline = eval_pipeline

        location_catalog, district_ward_catalog, ward_to_districts = _build_location_metadata(df_clean)
        city_count = len(location_catalog)
        district_count = sum(len(d) for d in district_ward_catalog.values())
        ward_count = sum(len(ws) for ws in location_catalog.values())

        accuracy = round(max(0.0, min(eval_metrics["r2_log"], 1.0)) * 100, 1)
        trained_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        model_id = f"{alg}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        duration_sec = round(time.time() - t_start, 2)

        metrics = {
            **eval_metrics,
            "train_r2_log": round(train_r2_log, 4),
            "accuracy": accuracy,
            "smearing_factor": round(smearing_factor, 4),
            "raw_bias_pct": eval_metrics_raw["bias_pct"],
            "raw_mae": eval_metrics_raw["mae"],
            "train_rows": int(len(X_tr)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "original_rows": int(n_raw),
            "cleaned_rows": int(n_clean),
            "duplicates_removed": int(n_dupes),
            "test_size": float(test_size),
            "split_method": split_method,
            "city_count": int(city_count),
            "district_count": int(district_count),
            "ward_count": int(ward_count),
        }

        bundle = {
            "model_version": 3,
            "target_transform": "log1p",
            "smearing_factor": float(smearing_factor),
            "model_id": model_id,
            "model": final_pipeline,
            "feats": FEATURE_COLUMNS,
            "te_feats": TE_FEATS,
            "ohe_feats": OHE_FEATS,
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
            "training_region": f"{city_count} Tỉnh/TP ({district_count} Quận/Huyện)",
            "city_count": int(city_count),
            "district_count": int(district_count),
            "ward_count": int(ward_count),
            "training_rows": int(n_clean),
            "dataset_source": "database/dataset.csv",
            "sklearn_version": sklearn.__version__,
            "numpy_version": np.__version__,
            "joblib_version": joblib.__version__,
            "python_version": platform.python_version(),
            "slope": -0.15,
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
                "city_count": city_count,
                "district_count": district_count,
                "ward_count": ward_count,
            },
            set_active=set_active,
        )

        if set_active:
            write_model_report_from_entry(entry)
            clear_location_cache()
            invalidate_dataset_cache()
            try:
                build_dataset_cache(force=False)
            except Exception:
                pass

        print(
            f"[DONE v3] {model_id} ({duration_sec}s) | smear={smearing_factor:.4f} | "
            f"R2={metrics['r2_price']:.4f} | R2_log={metrics['r2_log']:.4f} | "
            f"MAE={metrics['mae']/1e6:,.1f}M | RMSE={metrics['rmse']/1e6:,.1f}M | "
            f"MAPE={metrics['mape']:.1f}% | sMAPE={metrics['smape']:.1f}% | bias={metrics['bias_pct']:+.2f}%"
        )
        return {
            "model_id": model_id,
            "algorithm": alg,
            "algorithm_display": get_algorithm_display(alg),
            "mode": mode,
            "r2": round(metrics["r2_log"], 4),
            "r2_price": round(metrics["r2_price"], 4),
            "train_r2_log": round(train_r2_log, 4),
            "mae": round(metrics["mae"], 0),
            "rmse": round(metrics["rmse"], 0),
            "mape": metrics["mape"],
            "smape": metrics["smape"],
            "bias_pct": metrics["bias_pct"],
            "smearing_factor": metrics["smearing_factor"],
            "accuracy": accuracy,
            "train_rows": int(len(X_tr)),
            "test_rows": int(len(X_test)),
            "original_rows": int(n_raw),
            "cleaned_rows": int(n_clean),
            "duplicates_removed": int(n_dupes),
            "city_count": int(city_count),
            "district_count": int(district_count),
            "ward_count": int(ward_count),
            "trained_at": trained_at,
            "train_duration_sec": duration_sec,
            "params": used_params,
            "evaluation_split": split_method,
            "location_catalog": location_catalog,
        }
    except Exception as exc:
        duration_sec = round(time.time() - t_start, 2)
        try:
            record_training_failure(
                algorithm=alg, mode=mode, params=used_params,
                error_message=str(exc), duration_sec=duration_sec,
            )
        except Exception:
            pass
        raise


def compare_models(
    test_size: float = 0.2,
    mode: str = "sale",
    output_path: Path = COMPARISON_PATH,
    max_train_samples: int = 0,
) -> pd.DataFrame:
    df_raw = load_dataset()
    df_clean, clean_meta = clean_dataset(df_raw, mode=mode)
    print(f"[compare v3] Raw: {clean_meta['original_rows']:,} -> Clean ({mode}): {clean_meta['cleaned_rows']:,}")

    train_full_df, test_df, split_method = _split_train_test(df_clean, test_size)
    tr_sub_df, val_df, _ = _split_train_test(train_full_df, 0.15)
    train_eval = _sample_keep_small_cities(tr_sub_df, max_train_samples)

    X_tr = train_eval[FEATURE_COLUMNS]
    y_tr_log = np.log1p(train_eval["price"].to_numpy())
    X_val = val_df[FEATURE_COLUMNS]
    y_val_log = np.log1p(val_df["price"].to_numpy())
    X_test = test_df[FEATURE_COLUMNS]
    y_test_price = test_df["price"].to_numpy()

    configs = [
        ("linear_regression", {}),
        ("random_forest", {"n_estimators": 120, "max_depth": 18, "min_samples_split": 8, "min_samples_leaf": 3}),
        ("gradient_boosting", {"n_estimators": 600, "max_depth": 12, "learning_rate": 0.04, "min_samples_leaf": 25}),
    ]

    results = []
    for alg, kw in configs:
        ts = time.time()
        est, used_params = get_estimator(alg, **kw)
        pipe = build_pipeline(est, alg)
        pipe.fit(X_tr, y_tr_log)
        smear = _compute_smearing(y_val_log, pipe.predict(X_val))
        pred_te_price = np.expm1(np.clip(pipe.predict(X_test), 10.0, 29.0)) * smear
        ev = _evaluate_full(y_test_price, pred_te_price)
        train_r2_log = float(r2_score(y_tr_log, pipe.predict(X_tr)))
        dt = round(time.time() - ts, 1)
        print(
            f"  -> {alg:20s} ({dt:5.1f}s) | smear={smear:.4f} | R2={ev['r2_price']:.4f} | "
            f"R2l={ev['r2_log']:.4f} | MAE={ev['mae']/1e6:,.1f}M | RMSE={ev['rmse']/1e6:,.1f}M | "
            f"MAPE={ev['mape']:.1f}% | sMAPE={ev['smape']:.1f}% | bias={ev['bias_pct']:+.2f}%"
        )
        results.append({
            "algorithm": alg,
            "mae": ev["mae"],
            "rmse": ev["rmse"],
            "r2": ev["r2_price"],
            "r2_log": ev["r2_log"],
            "mape": ev["mape"],
            "smape": ev["smape"],
            "bias_pct": ev["bias_pct"],
            "smearing_factor": round(smear, 4),
            "train_r2_log": round(train_r2_log, 4),
            "train_rows": len(X_tr),
            "test_rows": len(X_test),
            "split_method": split_method,
            "train_sec": dt,
        })

    comparison = pd.DataFrame(results)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"[compare v3] Saved comparison to {output_path}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithm",
        choices=["linear_regression", "random_forest", "gradient_boosting"],
        default="gradient_boosting",
    )
    parser.add_argument("--n-estimators", type=int, default=600)
    parser.add_argument("--max-depth", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.04)
    parser.add_argument("--min-samples-split", type=int, default=8)
    parser.add_argument("--min-samples-leaf", type=int, default=25)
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
