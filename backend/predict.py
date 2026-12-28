"""
predict.py — Dự đoán giá nhà đồng bộ chính xác với mô hình đang hoạt động trong Model Registry.

Đảm bảo:
- Load đúng mô hình được quản trị viên chọn và lưu trong models/model_registry.json.
- KHÔNG tự động fallback sang thuật toán khác khi mô hình lỗi hoặc không tồn tại.
- Kiểm tra tương thích phiên bản scikit-learn rõ ràng (tránh lỗi khó hiểu __cinit__).
- Tiền xử lý đầu vào khớp hoàn toàn với Pipeline lúc huấn luyện.
- Load mô hình một lần (thread-safe) và tái sử dụng cho mọi request.
"""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn

from backend.location_service import (
    get_active_location_catalog,
    validate_location,
    validate_district_ward,
    normalize_district,
    normalize_direction,
    natural_sort_key,
    StreetValidator,
    get_active_street_catalog,
    clear_location_cache,
    clear_street_catalog_cache,
)
from backend.model_registry import (
    get_active_model_path,
    get_active_model_entry,
    get_algorithm_display,
)

ROOT_DIR   = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "trained_model.pkl"

_MODEL_LOCK = threading.Lock()
_bundle: dict[str, Any] | None = None
_bundle_path: Path | None = None
_bundle_model_id: str | None = None
_bundle_mtime: float = 0.0

FEATURE_COLUMNS = [
    "location", "district", "district_ward", "property_type",
    "street_clean", "direction", "log_area", "rooms", "toilets",
    "floors", "frontage", "road_width",
]

HOUSE_TYPE_TO_DATASET = {
    "nha_pho": "Nhà",
    "nhà phố": "Nhà",
    "nhà riêng": "Nhà",
    "nhà": "Nhà",
    "biet_thu": "Biệt thự/Nhà liền kề",
    "biệt thự": "Biệt thự/Nhà liền kề",
    "biệt thự/nhà liền kề": "Biệt thự/Nhà liền kề",
    "chung_cu": "Nhà",
    "dat_nen": "Nhà",
}

PRIME_STREETS: dict[str, float] = {}  # Giữ tương thích import cũ (không áp hệ số cứng cho model v2)


def _format_load_error(err: Exception, path: Path) -> RuntimeError:
    msg = str(err)
    entry = get_active_model_entry()
    saved_sk = (entry or {}).get("sklearn_version", "")
    if "__cinit__" in msg or "takes exactly" in msg or "_loss" in msg or "InconsistentVersion" in msg:
        ver_hint = f" (mô hình: scikit-learn {saved_sk}, hiện tại: scikit-learn {sklearn.__version__})" if saved_sk else f" (hiện tại: scikit-learn {sklearn.__version__})"
        return RuntimeError(
            f"Không thể tải mô hình '{path.name}' do xung đột phiên bản scikit-learn{ver_hint}. "
            f"Vui lòng chạy ứng dụng bằng cùng một môi trường Python đã dùng để huấn luyện, hoặc vào /admin/train để huấn luyện lại mô hình."
        )
    return RuntimeError(f"Không thể tải mô hình '{path.name}': {msg}")


def load_model(force_reload: bool = False) -> dict[str, Any]:
    """Tải đúng mô hình đang active một lần duy nhất (thread-safe). Tự phát hiện nếu active model đổi."""
    global _bundle, _bundle_path, _bundle_model_id, _bundle_mtime

    entry = get_active_model_entry()
    active_id = (entry or {}).get("model_id")
    target_path = get_active_model_path()
    if not target_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file mô hình AI đang hoạt động ({target_path.name}). "
            f"Quản trị viên vui lòng vào /admin/train để huấn luyện mô hình trước."
        )

    current_mtime = target_path.stat().st_mtime
    if (
        not force_reload
        and _bundle is not None
        and _bundle_path == target_path
        and _bundle_model_id == active_id
        and _bundle_mtime == current_mtime
    ):
        return _bundle

    with _MODEL_LOCK:
        entry = get_active_model_entry()
        active_id = (entry or {}).get("model_id")
        target_path = get_active_model_path()
        current_mtime = target_path.stat().st_mtime
        if (
            not force_reload
            and _bundle is not None
            and _bundle_path == target_path
            and _bundle_model_id == active_id
            and _bundle_mtime == current_mtime
        ):
            return _bundle

        # Kiểm tra sớm phiên bản scikit-learn từ registry trước khi unpickle
        if entry and entry.get("sklearn_version") and entry["sklearn_version"] != sklearn.__version__:
            raise RuntimeError(
                f"Xung đột phiên bản scikit-learn: mô hình '{target_path.name}' được huấn luyện bằng "
                f"scikit-learn {entry['sklearn_version']}, nhưng môi trường hiện tại đang chạy scikit-learn {sklearn.__version__}. "
                f"Vui lòng chạy ứng dụng bằng đúng môi trường Python (khuyên dùng: python app.py) hoặc huấn luyện lại tại /admin/train."
            )

        try:
            loaded = joblib.load(target_path)
        except Exception as exc:
            raise _format_load_error(exc, target_path) from exc

        if not isinstance(loaded, dict) or "model" not in loaded:
            raise RuntimeError(f"File mô hình '{target_path.name}' không đúng định dạng bundle hợp lệ.")

        saved_sk = loaded.get("sklearn_version")
        if saved_sk and saved_sk != sklearn.__version__:
            raise RuntimeError(
                f"Xung đột phiên bản scikit-learn: mô hình '{target_path.name}' được huấn luyện bằng "
                f"scikit-learn {saved_sk}, nhưng môi trường hiện tại đang chạy scikit-learn {sklearn.__version__}. "
                f"Vui lòng chạy ứng dụng bằng đúng môi trường Python hoặc huấn luyện lại tại /admin/train."
            )

        _bundle = loaded
        _bundle_path = target_path
        _bundle_model_id = active_id
        _bundle_mtime = current_mtime
        return _bundle


def reload_model() -> dict[str, Any]:
    global _bundle, _bundle_path, _bundle_model_id, _bundle_mtime
    with _MODEL_LOCK:
        _bundle = None
        _bundle_path = None
        _bundle_model_id = None
        _bundle_mtime = 0.0
    clear_location_cache()
    clear_street_catalog_cache()
    try:
        from backend.property_map import invalidate_map_cache
        invalidate_map_cache()
    except Exception:
        pass
    return load_model(force_reload=True)


def _to_opt_float(val: Any, min_v: float, max_v: float) -> float:
    if val in (None, ""):
        return float("nan")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    if not np.isfinite(f) or f < min_v or f > max_v:
        return float("nan")
    return f


def _resolve_district(bundle: dict, norm_city: str, norm_ward: str, raw_district: str) -> str:
    if raw_district:
        return normalize_district(raw_district, norm_city)
    if norm_ward:
        w2d = (bundle.get("ward_to_districts") or {}).get(norm_city, {})
        candidates = w2d.get(norm_ward, [])
        if len(candidates) == 1:
            return candidates[0]
    return ""


def _predict_v3(bundle: dict, form_data: dict, norm_city: str, norm_ward: str, area: float, rooms: float, toilets: float) -> tuple[float, str]:
    from backend.train_model import add_engineered_features, FEATURE_COLUMNS as V3_FEATS
    raw_district = str(form_data.get("district") or "").strip()
    norm_district = _resolve_district(bundle, norm_city, norm_ward, raw_district)

    ht_raw = str(form_data.get("house_type") or "").strip().lower()
    prop_type = HOUSE_TYPE_TO_DATASET.get(ht_raw, "Nhà")

    street_clean = str(form_data.get("street") or "").strip().lower()
    direction = normalize_direction(form_data.get("direction") or "")

    floors = _to_opt_float(form_data.get("floors"), 1.0, 30.0)
    frontage = _to_opt_float(form_data.get("frontage"), 1.0, 50.0)
    road_width = _to_opt_float(form_data.get("road_width"), 0.5, 60.0)

    raw_df = pd.DataFrame([{
        "location": norm_city,
        "district": norm_district,
        "ward": norm_ward,
        "property_type": prop_type,
        "street_clean": street_clean,
        "direction": direction,
        "area": float(max(area, 1.0)),
        "rooms": rooms if rooms > 0 else float("nan"),
        "toilets": toilets if toilets > 0 else float("nan"),
        "floors": floors,
        "frontage": frontage,
        "road_width": road_width,
    }])
    X = add_engineered_features(raw_df)[bundle.get("feats") or V3_FEATS]
    log_pred = float(bundle["model"].predict(X)[0])
    target_tf = bundle.get("target_transform", "log1p")
    smearing = float(bundle.get("smearing_factor", 1.0))
    if target_tf == "log1p":
        price = float(np.expm1(np.clip(log_pred, 10.0, 29.0)) * smearing)
    else:
        price = float(np.exp(np.clip(log_pred, 10.0, 29.0)) * smearing)
    return max(price, 0.0), norm_district


def _predict_v2(bundle: dict, form_data: dict, norm_city: str, norm_ward: str, area: float, rooms: float, toilets: float) -> tuple[float, str]:
    raw_district = str(form_data.get("district") or "").strip()
    norm_district = _resolve_district(bundle, norm_city, norm_ward, raw_district)
    district_ward = f"{norm_district}::{norm_ward}" if norm_ward else f"{norm_district}::"

    ht_raw = str(form_data.get("house_type") or "").strip().lower()
    prop_type = HOUSE_TYPE_TO_DATASET.get(ht_raw, "Nhà")

    street_clean = str(form_data.get("street") or "").strip().lower()
    direction = normalize_direction(form_data.get("direction") or "")

    floors = _to_opt_float(form_data.get("floors"), 1.0, 30.0)
    frontage = _to_opt_float(form_data.get("frontage"), 1.0, 50.0)
    road_width = _to_opt_float(form_data.get("road_width"), 0.5, 60.0)

    X = pd.DataFrame([{
        "location": norm_city,
        "district": norm_district,
        "district_ward": district_ward,
        "property_type": prop_type,
        "street_clean": street_clean,
        "direction": direction,
        "log_area": float(np.log(max(area, 1.0))),
        "rooms": rooms if rooms > 0 else float("nan"),
        "toilets": toilets if toilets > 0 else float("nan"),
        "floors": floors,
        "frontage": frontage,
        "road_width": road_width,
    }])

    log_price_pred = float(bundle["model"].predict(X)[0])
    price = float(np.exp(np.clip(log_price_pred, 10.0, 29.0)))
    return max(price, 0.0), norm_district


def _predict_legacy_v1(bundle: dict, area: float, norm_city: str, norm_ward: str, rooms: float, toilets: float) -> float:
    slope = float(bundle["slope"])
    intercept = float(bundle["intercept"])
    log_ppm_base = intercept + slope * np.log(max(area, 1.0))
    X = pd.DataFrame([{
        "location": norm_city,
        "ward": norm_ward,
        "rooms": rooms,
        "toilets": toilets,
    }])
    log_ppm_quality = float(bundle["model"].predict(X)[0])
    return max(float(np.exp(log_ppm_base + log_ppm_quality) * area), 0.0)


def get_model_location_hierarchy() -> dict[str, Any]:
    """
    Trả về phân cấp địa chỉ (Tỉnh/TP -> Quận/Huyện -> Phường/Xã) đồng bộ CHÍNH XÁC
    với dữ liệu đã dùng để huấn luyện mô hình đang hoạt động (không hardcode).
    Tự động sắp xếp tự nhiên và loại trùng lặp.
    """
    try:
        bundle = load_model()
    except Exception:
        bundle = None

    if isinstance(bundle, dict) and bundle.get("district_ward_catalog"):
        raw_dw = bundle["district_ward_catalog"]
        cities = sorted(list(raw_dw.keys()), key=natural_sort_key)
        districts_by_city: dict[str, list[str]] = {}
        wards_by_city_district: dict[str, dict[str, list[str]]] = {}
        wards_by_city: dict[str, list[str]] = {}

        for city in cities:
            dist_map = raw_dw.get(city) or {}
            d_list = sorted(list(dist_map.keys()), key=natural_sort_key)
            districts_by_city[city] = d_list
            wards_by_city_district[city] = {}
            city_wards_set: set[str] = set()
            for dist in d_list:
                ws = sorted(set(str(w) for w in (dist_map.get(dist) or []) if str(w).strip()), key=natural_sort_key)
                wards_by_city_district[city][dist] = ws
                city_wards_set.update(ws)
            wards_by_city[city] = sorted(city_wards_set, key=natural_sort_key)

        return {
            "source": "active_model",
            "model_id": bundle.get("model_id"),
            "cities": cities,
            "districts_by_city": districts_by_city,
            "wards_by_city": wards_by_city,
            "wards_by_city_district": wards_by_city_district,
        }

    # Fallback khi chưa có mô hình v2: đọc từ dataset_cache hoặc catalog
    from backend.dataset_cache import get_cached_locations
    locs = get_cached_locations()
    if locs.get("cities"):
        cities = sorted(list(locs["cities"]), key=natural_sort_key)
        d_by_c = {
            c: sorted(list(locs.get("districts_by_city", {}).get(c, [])), key=natural_sort_key)
            for c in cities
        }
        w_by_cd = {
            c: {
                d: sorted(set(locs.get("wards_by_city_district", {}).get(c, {}).get(d, [])), key=natural_sort_key)
                for d in d_by_c[c]
            }
            for c in cities
        }
        w_by_c = {
            c: sorted(set(locs.get("wards_by_city", {}).get(c, [])), key=natural_sort_key)
            for c in cities
        }
        return {
            "source": "dataset_cache",
            "model_id": None,
            "cities": cities,
            "districts_by_city": d_by_c,
            "wards_by_city": w_by_c,
            "wards_by_city_district": w_by_cd,
        }

    cat = get_active_location_catalog()
    cities = sorted(list(cat.keys()), key=natural_sort_key)
    return {
        "source": "location_catalog",
        "model_id": None,
        "cities": cities,
        "districts_by_city": {c: [] for c in cities},
        "wards_by_city": {c: sorted(set(cat.get(c, [])), key=natural_sort_key) for c in cities},
        "wards_by_city_district": {c: {} for c in cities},
    }


def predict_price(
    form_data: dict,
    street_catalog: dict[str, dict[str, list[str]]] | None = None,
    allow_unknown_ward: bool = False,
) -> dict[str, Any]:
    """Dự đoán giá nhà từ mô hình đang kích hoạt (không tự ý chuyển sang mô hình khác)."""
    bundle = load_model()

    catalog = bundle.get("location_catalog") or get_active_location_catalog()
    dw_catalog = bundle.get("district_ward_catalog") or {}
    city_raw = form_data.get("city", "")
    district_raw = str(form_data.get("district") or "").strip()
    ward_raw = form_data.get("ward", "")

    # Nếu người dùng chọn/gửi kèm Quận/Huyện và mô hình có catalog 3 cấp -> kiểm tra chặt chẽ Quận/Huyện -> Phường/Xã
    if dw_catalog and district_raw:
        norm_city, norm_district_checked, norm_ward = validate_district_ward(
            city_raw, district_raw, ward_raw, dw_catalog, allow_unknown_ward=allow_unknown_ward
        )
        form_data = dict(form_data)
        form_data["district"] = norm_district_checked
    else:
        norm_city, norm_ward = validate_location(city_raw, ward_raw, catalog, allow_unknown_ward=allow_unknown_ward)

    try:
        area = float(form_data.get("area") or 0)
    except (ValueError, TypeError):
        raise ValueError("Diện tích không hợp lệ. Vui lòng nhập số dương.")
    if area <= 0:
        raise ValueError("Diện tích sử dụng phải lớn hơn 0 m².")

    try:
        rooms = float(form_data.get("bedrooms") or 0)
    except (ValueError, TypeError):
        rooms = 0.0
    if rooms < 0:
        raise ValueError("Số phòng ngủ không thể là số âm.")

    try:
        toilets = float(form_data.get("bathrooms") or 0)
    except (ValueError, TypeError):
        toilets = 0.0
    if toilets < 0:
        raise ValueError("Số phòng vệ sinh không thể là số âm.")

    if street_catalog is None:
        street_catalog = get_active_street_catalog()
    street_res = StreetValidator(street_catalog=street_catalog).validate(
        norm_city, norm_ward, form_data.get("street")
    )

    if bundle.get("model_version") == 3:
        price, norm_district = _predict_v3(bundle, form_data, norm_city, norm_ward, area, rooms, toilets)
    elif bundle.get("model_version") == 2:
        price, norm_district = _predict_v2(bundle, form_data, norm_city, norm_ward, area, rooms, toilets)
    else:
        price = _predict_legacy_v1(bundle, area, norm_city, norm_ward, rooms, toilets)
        norm_district = normalize_district(form_data.get("district", ""), norm_city)

    is_city_level = (norm_ward == "")
    if is_city_level:
        margin = 0.22
    elif norm_district and norm_ward:
        margin = 0.12
    else:
        margin = 0.16

    accuracy = bundle.get("accuracy")
    if accuracy is None:
        entry = get_active_model_entry()
        if entry and entry.get("metrics"):
            accuracy = entry["metrics"].get("accuracy")
    if accuracy is None:
        accuracy = 0.0

    alg = bundle.get("algorithm", "unknown")
    algo_display = bundle.get("algorithm_display") or get_algorithm_display(alg)

    return {
        "price": round(price, 0),
        "min_price": round(price * (1 - margin), 0),
        "max_price": round(price * (1 + margin), 0),
        "confidence": accuracy,
        "algorithm": algo_display,
        "algorithm_key": alg,
        "model_id": bundle.get("model_id"),
        "city": norm_city,
        "district": norm_district,
        "ward": norm_ward if norm_ward else "Toàn thành phố (Mặt bằng chung)",
        "is_city_level": is_city_level,
        "street": street_res.get("street", ""),
        "street_validation": street_res,
    }
