"""
dataset_cache.py — Bộ nhớ đệm thống kê & danh mục địa điểm được tổng hợp trước từ database/dataset.csv thực tế.

Mục đích:
- Tránh việc đọc lại toàn bộ file CSV 680MB mỗi khi người dùng chuyển trang (/ , /compare, /map, /admin/train, /chat).
- Không dùng dữ liệu giả hay hardcode: 100% số liệu được tính toán từ database/dataset.csv thực tế.
- Tự động cập nhật cache khi file database/dataset.csv thay đổi (so sánh size + mtime_ns).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backend.location_service import (
    normalize_city,
    normalize_district,
    normalize_ward,
    normalize_street,
    normalize_direction,
    natural_sort_key,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT_DIR / "database" / "dataset.csv"
CACHE_PATH = ROOT_DIR / "models" / "dataset_cache.json"

_CACHE_LOCK = threading.Lock()
_MEMORY_CACHE: dict[str, Any] | None = None
_MEMORY_CACHE_SIG: tuple[int, int] | None = None

RENT_PATTERN = (
    r"cho thuê|cần thuê|tìm thuê|thuê nhà|thuê nguyên căn|"
    r"\bcho thue\b|\bcan thue\b|\btim thue\b|\bthue nha\b|"
    r"/tháng|/thang|mỗi tháng|moi thang|per month"
)

USE_COLS = [
    "title", "property_type_name", "price", "area",
    "location", "ward", "district_name", "district",
    "street_name", "rooms", "toilets", "floor_count",
    "frontage_width", "road_width", "house_direction", "published_at",
]


def _dataset_signature() -> tuple[int, int] | None:
    if not DATASET_PATH.exists():
        return None
    st = DATASET_PATH.stat()
    return (int(st.st_size), int(st.st_mtime_ns))


def _round_float(val: Any, digits: int = 2) -> float:
    try:
        f = float(val)
        if not np.isfinite(f):
            return 0.0
        return round(f, digits)
    except Exception:
        return 0.0


def build_dataset_cache(force: bool = False) -> dict[str, Any]:
    """Đọc database/dataset.csv một lần, tính toán toàn bộ thống kê thực tế và lưu JSON gọn nhẹ."""
    global _MEMORY_CACHE, _MEMORY_CACHE_SIG

    sig = _dataset_signature()
    if sig is None:
        return {
            "exists": False,
            "source_size": 0,
            "source_mtime_ns": 0,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "stats": {
                "total": 0, "valid": 0, "invalid": 0,
                "sales_count": 0, "rents_count": 0,
                "cities_count": 0, "districts_count": 0, "wards_count": 0,
                "avg_price": 0, "median_price": 0, "avg_price_per_m2": 0,
                "last_updated": "N/A",
            },
            "charts": {
                "price_buckets": {"labels": [], "counts": []},
                "property_types": {"labels": [], "counts": [], "percentages": []},
            },
            "locations": {
                "cities": [],
                "districts_by_city": {},
                "wards_by_city": {},
                "wards_by_city_district": {},
                "ward_to_districts": {},
            },
            "district_stats": {},
        }

    # Check disk cache if not forcing rebuild
    if not force and CACHE_PATH.exists():
        try:
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            if (
                data.get("source_size") == sig[0]
                and data.get("source_mtime_ns") == sig[1]
                and data.get("version") == 5
            ):
                _MEMORY_CACHE = data
                _MEMORY_CACHE_SIG = sig
                return data
        except Exception:
            pass

    # Detect actual columns without reading entire file
    header_cols = list(pd.read_csv(DATASET_PATH, nrows=0).columns)
    read_cols = [c for c in USE_COLS if c in header_cols]
    df = pd.read_csv(DATASET_PATH, usecols=read_cols, low_memory=False)
    total_rows = int(len(df))

    # Column normalization
    if "location" not in df.columns and "province_name" in header_cols:
        df["location"] = pd.read_csv(DATASET_PATH, usecols=["province_name"])["province_name"]
    if "district" not in df.columns:
        if "district_name" in df.columns:
            df["district"] = df["district_name"]
        else:
            df["district"] = ""
    if "ward" not in df.columns:
        df["ward"] = ""
    if "title" not in df.columns:
        df["title"] = ""
    if "property_type_name" not in df.columns:
        df["property_type_name"] = "Nhà"

    # Normalize prices/areas
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")

    # Fast vectorized unique-value mapping for cities/districts/wards (normalize district PER CITY!)
    city_uniques = df["location"].dropna().astype(str).unique()
    city_map = {v: normalize_city(v) for v in city_uniques}
    df["_city"] = df["location"].astype(str).map(city_map).fillna("")
    df.loc[df["location"].isna(), "_city"] = ""

    raw_dist_series = df["district"].fillna("").astype(str)
    pair_df = pd.DataFrame({"c": df["_city"], "d": raw_dist_series}).drop_duplicates()
    pair_map = {(c, d): normalize_district(d, c) for c, d in zip(pair_df["c"], pair_df["d"])}
    df["_district"] = [pair_map.get((c, d), "") for c, d in zip(df["_city"], raw_dist_series)]

    ward_uniques = df["ward"].dropna().astype(str).unique()
    ward_map = {v: normalize_ward(v) for v in ward_uniques}
    df["_ward"] = df["ward"].astype(str).map(ward_map).fillna("")
    df.loc[df["ward"].isna(), "_ward"] = ""

    df["_valid_loc"] = (df["_city"] != "") & (df["_ward"] != "")
    df["_valid_num"] = df["price"].notna() & df["area"].notna() & (df["price"] > 0) & (df["area"] > 0)

    title_lower = df["title"].fillna("").astype(str).str.lower()
    is_rent_title = title_lower.str.contains(RENT_PATTERN, regex=True, na=False)

    valid_all_mask = df["_valid_loc"] & df["_valid_num"] & (df["price"] >= 500_000) & (df["price"] <= 500_000_000_000) & (df["area"] >= 10) & (df["area"] <= 2_000)
    sale_mask = (
        valid_all_mask
        & (~is_rent_title)
        & (df["price"] >= 100_000_000)
        & (df["price"] <= 500_000_000_000)
    )
    rent_mask = valid_all_mask & ((df["price"] < 100_000_000) | is_rent_title)

    df_sale = df[sale_mask].copy()
    df_sale["_ppm"] = df_sale["price"] / df_sale["area"]
    df_sale = df_sale[df_sale["_ppm"].between(5_000_000, 3_000_000_000)].copy()

    # Deduplicate core fields for cleaner market statistics
    dedup_cols = [c for c in ["_city", "_district", "_ward", "street_name", "price", "area", "rooms", "toilets", "floor_count"] if c in df_sale.columns]
    if dedup_cols:
        df_sale_dedup = df_sale.drop_duplicates(subset=dedup_cols).copy()
    else:
        df_sale_dedup = df_sale

    # Price range buckets for Dashboard chart
    bucket_bins = [0, 2_000_000_000, 5_000_000_000, 10_000_000_000, 20_000_000_000, float("inf")]
    bucket_labels = ["< 2 Tỷ", "2 - 5 Tỷ", "5 - 10 Tỷ", "10 - 20 Tỷ", "> 20 Tỷ"]
    bucket_counts = np.histogram(df_sale_dedup["price"].to_numpy(), bins=bucket_bins)[0].tolist()

    # Property type shares for Dashboard doughnut chart
    pt_series = df_sale_dedup["property_type_name"].fillna("Khác").astype(str).str.strip()
    pt_counts = pt_series.value_counts()
    pt_total = max(1, int(pt_counts.sum()))
    pt_labels = [str(k) for k in pt_counts.index.tolist()]
    pt_vals = [int(v) for v in pt_counts.values.tolist()]
    pt_pcts = [round(v / pt_total * 100, 1) for v in pt_vals]

    # Prepare clean street series once (optional column) BEFORE slicing loc_df
    if "street_name" in df_sale_dedup.columns:
        st_uniques = df_sale_dedup["street_name"].dropna().astype(str).unique()
        st_map = {v: normalize_street(v) for v in st_uniques}
        df_sale_dedup["_street"] = df_sale_dedup["street_name"].astype(str).map(st_map).fillna("")
        df_sale_dedup.loc[df_sale_dedup["street_name"].isna(), "_street"] = ""
    else:
        df_sale_dedup["_street"] = ""

    # Location hierarchy (city -> district -> ward)
    loc_df = df_sale_dedup[df_sale_dedup["_city"] != ""]
    city_counts = loc_df["_city"].value_counts()
    cities = [str(c) for c in city_counts.index.tolist()]

    districts_by_city: dict[str, list[str]] = {}
    wards_by_city: dict[str, list[str]] = {}
    wards_by_city_district: dict[str, dict[str, list[str]]] = {}
    ward_to_districts: dict[str, dict[str, list[str]]] = {}
    streets_by_city_district: dict[str, dict[str, list[str]]] = {}
    streets_by_city_district_ward: dict[str, dict[str, dict[str, list[str]]]] = {}
    district_stats: dict[str, dict[str, Any]] = {}
    city_stats: dict[str, dict[str, Any]] = {}

    seg_bins = [0, 3_000_000_000, 7_000_000_000, 15_000_000_000, 30_000_000_000, 60_000_000_000, float("inf")]
    seg_labels = ["< 3 Tỷ", "3 - 7 Tỷ", "7 - 15 Tỷ", "15 - 30 Tỷ", "30 - 60 Tỷ", "> 60 Tỷ"]
    area_bins = [0, 40, 70, 120, 250, float("inf")]
    area_labels = ["< 40 m²", "40 - 70 m²", "70 - 120 m²", "120 - 250 m²", "> 250 m²"]

    all_wards_set = set()
    all_districts_count = 0

    for city in cities:
        sub_city = loc_df[loc_df["_city"] == city]
        c_prices = sub_city["price"].to_numpy()
        c_ppms = sub_city["_ppm"].to_numpy()
        c_areas = sub_city["area"].to_numpy()
        c_n = int(len(c_prices))

        # Price segments per city
        seg_counts = np.histogram(c_prices, bins=seg_bins)[0].tolist()
        c_segments = [
            {"label": lb, "count": int(cnt), "pct": round(cnt / max(1, c_n) * 100, 1)}
            for lb, cnt in zip(seg_labels, seg_counts)
        ]

        # Area bucket stats per city
        c_area_stats = []
        a_cut = pd.cut(sub_city["area"], bins=area_bins, labels=area_labels)
        for alb in area_labels:
            am = (a_cut == alb).to_numpy()
            if am.sum() > 0:
                ap = c_prices[am]
                appm = c_ppms[am]
                c_area_stats.append({
                    "label": alb,
                    "count": int(am.sum()),
                    "avg_price": _round_float(np.mean(ap), 0),
                    "median_price": _round_float(np.median(ap), 0),
                    "avg_price_per_m2": _round_float(np.mean(appm), 0),
                })

        # Property type stats per city
        c_pt_stats = []
        if "property_type_name" in sub_city.columns:
            for pt_name, pg in sub_city.groupby(sub_city["property_type_name"].fillna("Nhà").astype(str).str.strip()):
                pp = pg["price"].to_numpy()
                pppm = pg["_ppm"].to_numpy()
                c_pt_stats.append({
                    "type": str(pt_name),
                    "count": int(len(pp)),
                    "avg_price": _round_float(np.mean(pp), 0),
                    "median_price": _round_float(np.median(pp), 0),
                    "avg_price_per_m2": _round_float(np.mean(pppm), 0),
                })
            c_pt_stats.sort(key=lambda x: x["count"], reverse=True)

        # Bedroom stats per city (1..6+)
        c_bed_stats: dict[str, dict[str, Any]] = {}
        if "rooms" in sub_city.columns:
            r_num = pd.to_numeric(sub_city["rooms"], errors="coerce")
            for b_val in [1, 2, 3, 4, 5]:
                bm = (r_num == b_val).to_numpy()
                if bm.sum() >= 3:
                    bp = c_prices[bm]
                    ba = c_areas[bm]
                    bppm = c_ppms[bm]
                    c_bed_stats[str(b_val)] = {
                        "count": int(bm.sum()),
                        "avg_price": _round_float(np.mean(bp), 0),
                        "median_price": _round_float(np.median(bp), 0),
                        "min_price": _round_float(np.min(bp), 0),
                        "max_price": _round_float(np.max(bp), 0),
                        "avg_area": _round_float(np.mean(ba), 1),
                        "median_ppm": _round_float(np.median(bppm), 0),
                    }

        city_stats[city] = {
            "city": city,
            "count": c_n,
            "avg_price": _round_float(np.mean(c_prices), 0),
            "median_price": _round_float(np.median(c_prices), 0),
            "min_price": _round_float(np.min(c_prices), 0),
            "max_price": _round_float(np.max(c_prices), 0),
            "q25": _round_float(np.percentile(c_prices, 25), 0),
            "q75": _round_float(np.percentile(c_prices, 75), 0),
            "avg_price_per_m2": _round_float(np.mean(c_ppms), 0),
            "median_price_per_m2": _round_float(np.median(c_ppms), 0),
            "avg_area": _round_float(np.mean(c_areas), 1),
            "median_area": _round_float(np.median(c_areas), 1),
            "segments": c_segments,
            "area_buckets": c_area_stats,
            "property_types": c_pt_stats,
            "bedrooms": c_bed_stats,
        }

        d_sub = sub_city[sub_city["_district"] != ""]
        d_counts = d_sub["_district"].value_counts()
        d_list = [str(d) for d in d_counts.index.tolist()]
        districts_by_city[city] = d_list
        all_districts_count += len(d_list)

        w_list_city = sorted(
            [str(w) for w in sub_city[sub_city["_ward"] != ""]["_ward"].unique().tolist()],
            key=natural_sort_key,
        )
        wards_by_city[city] = w_list_city
        all_wards_set.update(w_list_city)

        wards_by_city_district[city] = {}
        ward_to_districts[city] = {}
        streets_by_city_district[city] = {}
        streets_by_city_district_ward[city] = {}
        district_stats[city] = {}

        for dist in d_list:
            sub_d = d_sub[d_sub["_district"] == dist]
            sub_d_wards = sorted(
                [str(w) for w in sub_d[sub_d["_ward"] != ""]["_ward"].unique().tolist()],
                key=natural_sort_key,
            )
            wards_by_city_district[city][dist] = sub_d_wards
            for w in sub_d_wards:
                ward_to_districts[city].setdefault(w, []).append(dist)

            # Real streets from dataset.csv for autocomplete (sorted by frequency desc)
            st_sub_d = sub_d[sub_d["_street"] != ""]
            if len(st_sub_d):
                st_counts_d = st_sub_d["_street"].value_counts()
                streets_by_city_district[city][dist] = [str(s) for s in st_counts_d.index.tolist()[:250]]
                streets_by_city_district_ward[city][dist] = {}
                for w_name, wg_st in st_sub_d[st_sub_d["_ward"] != ""].groupby("_ward"):
                    wc = wg_st["_street"].value_counts()
                    streets_by_city_district_ward[city][dist][str(w_name)] = [str(s) for s in wc.index.tolist()[:120]]
            else:
                streets_by_city_district[city][dist] = []
                streets_by_city_district_ward[city][dist] = {}

            prices = sub_d["price"].to_numpy()
            ppms = sub_d["_ppm"].to_numpy()
            areas = sub_d["area"].to_numpy()

            # Compute top wards stats inside this district
            top_wards = []
            ward_grp = sub_d[sub_d["_ward"] != ""].groupby("_ward")
            ward_rows = []
            for w_name, wg in ward_grp:
                wp = wg["price"].to_numpy()
                wppm = wg["_ppm"].to_numpy()
                ward_rows.append({
                    "ward": str(w_name),
                    "count": int(len(wp)),
                    "avg_price": _round_float(np.mean(wp), 0),
                    "median_price": _round_float(np.median(wp), 0),
                    "min_price": _round_float(np.min(wp), 0),
                    "max_price": _round_float(np.max(wp), 0),
                    "avg_price_per_m2": _round_float(np.mean(wppm), 0),
                })
            ward_rows.sort(key=lambda x: x["count"], reverse=True)
            top_wards = ward_rows[:25]

            district_stats[city][dist] = {
                "city": city,
                "district": dist,
                "count": int(len(prices)),
                "avg_price": _round_float(np.mean(prices), 0),
                "median_price": _round_float(np.median(prices), 0),
                "min_price": _round_float(np.min(prices), 0),
                "max_price": _round_float(np.max(prices), 0),
                "q25": _round_float(np.percentile(prices, 25), 0),
                "q75": _round_float(np.percentile(prices, 75), 0),
                "avg_price_per_m2": _round_float(np.mean(ppms), 0),
                "median_price_per_m2": _round_float(np.median(ppms), 0),
                "avg_area": _round_float(np.mean(areas), 1),
                "top_wards": top_wards,
                "ward_stats": {wr["ward"]: wr for wr in ward_rows},
            }

    last_dt = "N/A"
    if "published_at" in df.columns:
        dt_max = pd.to_datetime(df["published_at"], errors="coerce").max()
        if pd.notna(dt_max):
            last_dt = dt_max.strftime("%Y-%m-%d")

    payload: dict[str, Any] = {
        "version": 5,
        "exists": True,
        "source_size": sig[0],
        "source_mtime_ns": sig[1],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stats": {
            "total": total_rows,
            "valid": int(valid_all_mask.sum()),
            "invalid": int(total_rows - valid_all_mask.sum()),
            "sales_count": int(len(df_sale_dedup)),
            "sales_raw_count": int(len(df_sale)),
            "duplicates_removed": int(len(df_sale) - len(df_sale_dedup)),
            "rents_count": int(rent_mask.sum()),
            "cities_count": len(cities),
            "districts_count": all_districts_count,
            "wards_count": len(all_wards_set),
            "avg_price": _round_float(df_sale_dedup["price"].mean(), 0) if len(df_sale_dedup) else 0,
            "median_price": _round_float(df_sale_dedup["price"].median(), 0) if len(df_sale_dedup) else 0,
            "avg_price_per_m2": _round_float(df_sale_dedup["_ppm"].mean(), 0) if len(df_sale_dedup) else 0,
            "last_updated": last_dt,
        },
        "charts": {
            "price_buckets": {"labels": bucket_labels, "counts": bucket_counts},
            "property_types": {"labels": pt_labels, "counts": pt_vals, "percentages": pt_pcts},
        },
        "locations": {
            "cities": cities,
            "districts_by_city": districts_by_city,
            "wards_by_city": wards_by_city,
            "wards_by_city_district": wards_by_city_district,
            "ward_to_districts": ward_to_districts,
            "streets_by_city_district": streets_by_city_district,
            "streets_by_city_district_ward": streets_by_city_district_ward,
        },
        "district_stats": district_stats,
        "city_stats": city_stats,
    }

    # Atomic write
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dataset_cache.", suffix=".tmp", dir=CACHE_PATH.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, CACHE_PATH)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    _MEMORY_CACHE = payload
    _MEMORY_CACHE_SIG = sig
    return payload


def get_dataset_cache() -> dict[str, Any]:
    """Trả về cache từ RAM (<1ms) hoặc đọc từ đĩa JSON (<5ms), chỉ build lại khi CSV thực sự đổi."""
    global _MEMORY_CACHE, _MEMORY_CACHE_SIG
    sig = _dataset_signature()

    if _MEMORY_CACHE is not None and _MEMORY_CACHE_SIG == sig:
        return _MEMORY_CACHE

    with _CACHE_LOCK:
        if _MEMORY_CACHE is not None and _MEMORY_CACHE_SIG == sig:
            return _MEMORY_CACHE
        return build_dataset_cache(force=False)


def get_cached_locations() -> dict[str, Any]:
    return get_dataset_cache().get("locations", {})


def get_cached_stats() -> dict[str, Any]:
    return get_dataset_cache().get("stats", {})


def get_cached_charts() -> dict[str, Any]:
    return get_dataset_cache().get("charts", {})


def get_cached_city_stats(city: str = "") -> dict[str, Any]:
    all_stats = get_dataset_cache().get("city_stats", {})
    if not city:
        return all_stats
    canon = normalize_city(city)
    if canon in all_stats:
        return all_stats[canon]
    for k, v in all_stats.items():
        if k.lower() == str(city).strip().lower():
            return v
    return {}


def get_cached_district_stats(city: str = "") -> dict[str, dict[str, Any]]:
    all_stats = get_dataset_cache().get("district_stats", {})
    if not city:
        return all_stats
    canon = normalize_city(city)
    if canon in all_stats:
        return all_stats[canon]
    for k, v in all_stats.items():
        if k.lower() == str(city).strip().lower():
            return v
    return {}


def get_cached_streets(city: str, district: str = "", ward: str = "") -> list[str]:
    """Trả về danh sách tên đường thực tế từ dataset.csv theo (city, district, ward)."""
    locs = get_cached_locations()
    canon_c = normalize_city(city) if city else ""
    canon_d = normalize_district(district, canon_c) if district else ""
    norm_w = normalize_ward(ward) if ward else ""

    if not canon_c or not canon_d:
        return []

    if norm_w:
        scdw = locs.get("streets_by_city_district_ward", {})
        d_map = scdw.get(canon_c) or scdw.get(city) or {}
        w_map = d_map.get(canon_d) or d_map.get(district) or {}
        if norm_w in w_map:
            return list(w_map[norm_w])
        for k, v in w_map.items():
            if k.lower() == norm_w.lower():
                return list(v)

    scd = locs.get("streets_by_city_district", {})
    d_map = scd.get(canon_c) or scd.get(city) or {}
    return list(d_map.get(canon_d) or d_map.get(district) or [])


def invalidate_dataset_cache() -> None:
    global _MEMORY_CACHE, _MEMORY_CACHE_SIG
    _MEMORY_CACHE = None
    _MEMORY_CACHE_SIG = None
