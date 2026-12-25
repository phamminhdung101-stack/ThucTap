"""
Module so sánh giá bất động sản giữa các khu vực (Area Comparison Service)
HousePrice AI Platform — Tối ưu tốc độ bằng dataset_cache (không đọc lại CSV 680MB).
"""
from __future__ import annotations

import unicodedata
import numpy as np

from backend.dataset_cache import get_cached_locations, get_cached_district_stats
from backend.location_service import normalize_city, normalize_district

# Bảng màu đại diện phân biệt cho tối đa 5 khu vực so sánh
AREA_COLORS = [
    {"primary": "#3B82F6", "sub": "rgba(59, 130, 246, 0.2)", "border": "#60A5FA", "name": "Xanh dương"},
    {"primary": "#8B5CF6", "sub": "rgba(139, 92, 246, 0.2)", "border": "#A78BFA", "name": "Tím"},
    {"primary": "#06B6D4", "sub": "rgba(6, 182, 212, 0.2)", "border": "#22D3EE", "name": "Cyan"},
    {"primary": "#F59E0B", "sub": "rgba(245, 158, 11, 0.2)", "border": "#FBBF24", "name": "Cam"},
    {"primary": "#10B981", "sub": "rgba(16, 185, 129, 0.2)", "border": "#34D399", "name": "Xanh lá"},
]


def format_currency_vnd(price: float) -> str:
    """Định dạng số tiền sang chuẩn Tỷ / Triệu VNĐ."""
    if not np.isfinite(price) or price <= 0:
        return "0 VNĐ"
    if price >= 1_000_000_000:
        return f"{price / 1_000_000_000:.2f} Tỷ"
    elif price >= 1_000_000:
        return f"{price / 1_000_000:.1f} Triệu"
    elif price >= 1_000:
        return f"{price / 1_000:,.0f} Nghìn"
    return f"{price:,.0f} VNĐ"


def format_ppm_vnd(ppm: float) -> str:
    """Định dạng đơn giá trên mỗi m²."""
    if not np.isfinite(ppm) or ppm <= 0:
        return "0 đ/m²"
    if ppm >= 1_000_000_000:
        return f"{ppm / 1_000_000_000:.2f} Tỷ/m²"
    elif ppm >= 1_000_000:
        return f"{ppm / 1_000_000:.1f} Tr/m²"
    return f"{ppm:,.0f} đ/m²"


def get_available_provinces() -> list[str]:
    """Lấy danh sách tỉnh/thành phố có dữ liệu thực tế từ cache (không hardcode)."""
    locs = get_cached_locations()
    return list(locs.get("cities", []))


def get_districts_by_province(province: str) -> list[str]:
    """Lấy danh sách quận/huyện thuộc tỉnh/thành phố chỉ định từ dữ liệu thực tế."""
    locs = get_cached_locations()
    districts_map = locs.get("districts_by_city", {})
    if not districts_map:
        return []

    canon_p = normalize_city(province)
    if canon_p in districts_map:
        return list(districts_map[canon_p])

    p_norm = unicodedata.normalize("NFC", str(province)).strip().lower()
    for k, v in districts_map.items():
        if unicodedata.normalize("NFC", k).strip().lower() == p_norm:
            return list(v)
    return []


def compare_areas(province: str, districts: list[str],
                  time_range: str = "all", property_type: str = "all") -> dict:
    """
    Phân tích so sánh giá bất động sản giữa các quận/huyện được chọn từ số liệu thực tế đã cache.
    """
    if not districts:
        raise ValueError("Vui lòng chọn ít nhất 1 khu vực để so sánh.")
    if len(districts) > 5:
        raise ValueError("Chỉ được so sánh tối đa 5 khu vực cùng lúc để đảm bảo tính trực quan.")

    canon_p = normalize_city(province) or province
    dist_stats_map = get_cached_district_stats(canon_p)
    if not dist_stats_map:
        raise ValueError(f"Chưa có dữ liệu bất động sản cho tỉnh/thành phố '{province}'.")

    # Build lowercase lookup map for flexible matching
    lookup = {}
    for k, v in dist_stats_map.items():
        lookup[unicodedata.normalize("NFC", k).strip().lower()] = v

    areas_results = []
    for idx, d_name in enumerate(districts):
        norm_d = normalize_district(d_name, canon_p) or d_name
        stat = lookup.get(unicodedata.normalize("NFC", norm_d).strip().lower())
        if stat is None:
            stat = lookup.get(unicodedata.normalize("NFC", d_name).strip().lower())

        color_scheme = AREA_COLORS[idx % len(AREA_COLORS)]

        if not stat or stat.get("count", 0) == 0:
            areas_results.append({
                "name": norm_d,
                "province": canon_p,
                "color": color_scheme["primary"],
                "color_sub": color_scheme["sub"],
                "color_border": color_scheme["border"],
                "count": 0,
                "avg_price": 0,
                "median_price": 0,
                "min_price": 0,
                "max_price": 0,
                "avg_price_per_m2": 0,
                "median_price_per_m2": 0,
                "avg_area": 0,
                "price_formatted": "Không có dữ liệu",
                "median_formatted": "—",
                "min_formatted": "—",
                "max_formatted": "—",
                "ppm_formatted": "—",
                "area_formatted": "—",
                "sample_warning": "Khu vực này hiện chưa có dữ liệu giao dịch phù hợp.",
                "price_q25": 0,
                "price_q75": 0,
            })
            continue

        n_samples = int(stat["count"])
        avg_p = float(stat["avg_price"])
        med_p = float(stat["median_price"])
        min_p = float(stat["min_price"])
        max_p = float(stat["max_price"])
        q25_p = float(stat["q25"])
        q75_p = float(stat["q75"])
        avg_ppm = float(stat["avg_price_per_m2"])
        med_ppm = float(stat["median_price_per_m2"])
        avg_a = float(stat["avg_area"])

        warning = ""
        if n_samples < 15:
            warning = f"Số lượng mẫu hạn chế ({n_samples} tin). Số liệu mang tính tham khảo."

        areas_results.append({
            "name": stat["district"],
            "province": canon_p,
            "color": color_scheme["primary"],
            "color_sub": color_scheme["sub"],
            "color_border": color_scheme["border"],
            "count": n_samples,
            "avg_price": avg_p,
            "median_price": med_p,
            "min_price": min_p,
            "max_price": max_p,
            "avg_price_per_m2": avg_ppm,
            "median_price_per_m2": med_ppm,
            "avg_area": avg_a,
            "price_formatted": format_currency_vnd(avg_p),
            "median_formatted": format_currency_vnd(med_p),
            "min_formatted": format_currency_vnd(min_p),
            "max_formatted": format_currency_vnd(max_p),
            "ppm_formatted": format_ppm_vnd(avg_ppm),
            "area_formatted": f"{avg_a:.1f} m²",
            "sample_warning": warning,
            "price_q25": q25_p,
            "price_q75": q75_p,
        })

    # Xây dựng dữ liệu biểu đồ Chart.js
    labels = [a["name"] for a in areas_results]
    colors = [a["color"] for a in areas_results]
    borders = [a["color_border"] for a in areas_results]

    chart_avg_price = {
        "labels": labels,
        "datasets": [{
            "label": "Giá trung bình (Tỷ VNĐ)",
            "data": [round(a["avg_price"] / 1_000_000_000, 2) for a in areas_results],
            "backgroundColor": colors,
            "borderColor": borders,
            "borderWidth": 1.5,
            "borderRadius": 8,
        }]
    }

    chart_ppm = {
        "labels": labels,
        "datasets": [{
            "label": "Đơn giá trung bình (Triệu VNĐ/m²)",
            "data": [round(a["avg_price_per_m2"] / 1_000_000, 1) for a in areas_results],
            "backgroundColor": colors,
            "borderColor": borders,
            "borderWidth": 1.5,
            "borderRadius": 8,
        }]
    }

    chart_price_range = {
        "labels": labels,
        "datasets": [
            {
                "label": "Mức thấp (Q25)",
                "data": [round(a["price_q25"] / 1_000_000_000, 2) for a in areas_results],
                "backgroundColor": "rgba(16, 185, 129, 0.7)",
                "borderRadius": 6,
            },
            {
                "label": "Trung vị (Median)",
                "data": [round(a["median_price"] / 1_000_000_000, 2) for a in areas_results],
                "backgroundColor": "rgba(59, 130, 246, 0.7)",
                "borderRadius": 6,
            },
            {
                "label": "Mức cao (Q75)",
                "data": [round(a["price_q75"] / 1_000_000_000, 2) for a in areas_results],
                "backgroundColor": "rgba(236, 72, 153, 0.7)",
                "borderRadius": 6,
            }
        ]
    }

    chart_samples = {
        "labels": labels,
        "datasets": [{
            "label": "Số lượng tin đăng",
            "data": [a["count"] for a in areas_results],
            "backgroundColor": colors,
            "borderColor": borders,
            "borderWidth": 1.5,
            "borderRadius": 8,
        }]
    }

    insights = _generate_comparison_insights(areas_results, canon_p)

    return {
        "success": True,
        "province": canon_p,
        "areas": areas_results,
        "charts": {
            "avg_price": chart_avg_price,
            "price_per_m2": chart_ppm,
            "price_range": chart_price_range,
            "samples": chart_samples,
        },
        "insights": insights,
    }


def _generate_comparison_insights(areas: list[dict], province: str) -> list[dict]:
    """Tạo các phân tích so sánh định lượng hoàn toàn từ số liệu thực tế."""
    valid_areas = [a for a in areas if a["count"] > 0]
    if not valid_areas:
        return [{
            "type": "warn",
            "icon": "ph-warning-circle",
            "text": f"Không tìm thấy mẫu tin giao dịch hợp lệ nào cho các khu vực đã chọn tại {province}."
        }]

    insights = []

    sorted_by_price = sorted(valid_areas, key=lambda x: x["avg_price"], reverse=True)
    highest_p = sorted_by_price[0]
    lowest_p = sorted_by_price[-1]

    if len(valid_areas) >= 2 and lowest_p["avg_price"] > 0:
        ratio = (highest_p["avg_price"] - lowest_p["avg_price"]) / lowest_p["avg_price"] * 100
        insights.append({
            "type": "price",
            "icon": "ph-trend-up",
            "text": (
                f"Khu vực có giá nhà trung bình cao nhất là <strong>{highest_p['name']}</strong> "
                f"({highest_p['price_formatted']}), cao hơn khoảng <strong>{ratio:.1f}%</strong> "
                f"so với khu vực có giá thấp nhất là <strong>{lowest_p['name']}</strong> ({lowest_p['price_formatted']})."
            )
        })
    else:
        insights.append({
            "type": "price",
            "icon": "ph-tag",
            "text": f"Khu vực <strong>{highest_p['name']}</strong> có mức giá nhà trung bình ghi nhận là <strong>{highest_p['price_formatted']}</strong>."
        })

    sorted_by_ppm = sorted(valid_areas, key=lambda x: x["avg_price_per_m2"], reverse=True)
    highest_ppm = sorted_by_ppm[0]
    lowest_ppm = sorted_by_ppm[-1]

    if len(valid_areas) >= 2 and lowest_ppm["avg_price_per_m2"] > 0:
        ppm_diff = highest_ppm["avg_price_per_m2"] - lowest_ppm["avg_price_per_m2"]
        insights.append({
            "type": "ppm",
            "icon": "ph-ruler",
            "text": (
                f"Về đơn giá theo diện tích đất, <strong>{highest_ppm['name']}</strong> dẫn đầu với "
                f"<strong>{highest_ppm['ppm_formatted']}</strong>, chênh lệch <strong>{format_ppm_vnd(ppm_diff)}</strong> "
                f"so với <strong>{lowest_ppm['name']}</strong> ({lowest_ppm['ppm_formatted']})."
            )
        })

    sorted_by_count = sorted(valid_areas, key=lambda x: x["count"], reverse=True)
    top_supply = sorted_by_count[0]
    insights.append({
        "type": "supply",
        "icon": "ph-database",
        "text": (
            f"Khu vực có mật độ giao dịch và số lượng mẫu phong phú nhất là <strong>{top_supply['name']}</strong> "
            f"với <strong>{top_supply['count']:,}</strong> bản ghi thực tế (đã loại bỏ tin trùng lặp)."
        )
    })

    low_sample_areas = [a["name"] for a in valid_areas if a["count"] < 15]
    if low_sample_areas:
        insights.append({
            "type": "warn",
            "icon": "ph-warning",
            "text": (
                f"Lưu ý: Khu vực <strong>{', '.join(low_sample_areas)}</strong> có số lượng mẫu dưới 15 tin đăng. "
                f"Các chỉ số giá trị có thể chịu ảnh hưởng cục bộ bởi một số bất động sản cá biệt."
            )
        })

    return insights
