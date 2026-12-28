"""
Blueprint định tuyến cho Chức năng Bản đồ giá bất động sản Toàn quốc Leaflet & OpenStreetMap
HousePrice AI Platform
"""
from flask import Blueprint, render_template, request, jsonify
from backend.comparison import get_available_provinces
from backend.property_map import get_property_map_data, NATIONWIDE_CENTER

map_bp = Blueprint("map_views", __name__)


def _parse_opt_float(val: str) -> float:
    if not val:
        return 0.0
    return float(val)


@map_bp.route("/map")
def map_page():
    """Trang giao diện bản đồ giá bất động sản toàn quốc với Leaflet & OpenStreetMap."""
    provinces = get_available_provinces()
    default_province = "all"

    try:
        initial_data = get_property_map_data(province="all")
    except Exception as e:
        print(f"[WARN] Error fetching initial map data: {e}")
        initial_data = {
            "success": False,
            "items": [],
            "heatmap": [],
            "center": dict(NATIONWIDE_CENTER),
            "total": 0,
            "total_listings": 0,
            "displayed": 0,
            "province": "all",
            "province_label": "Toàn quốc",
            "district": "",
            "ward": "",
            "price_source": "dataset",
            "stats": {},
            "model_info": {"ai_available": False, "ai_error": str(e)},
            "available_property_types": [],
            "notice": f"Không thể tải dữ liệu bản đồ: {e}",
        }

    return render_template(
        "map.html",
        provinces=provinces,
        default_province=default_province,
        districts=[],
        property_types=initial_data.get("available_property_types", []),
        initial_data=initial_data,
    )


@map_bp.route("/api/map/config")
def api_map_config():
    """Thông tin cấu hình bản đồ Leaflet OpenStreetMap (miễn phí, không cần API Key)."""
    provinces = get_available_provinces()
    return jsonify({
        "success": True,
        "provider": "leaflet_osm",
        "default_center": {"lat": 10.8231, "lng": 106.6297, "zoom": 11},
        "nationwide_center": dict(NATIONWIDE_CENTER),
        "default_province": "all",
        "province_count": len(provinces),
        "provinces": provinces,
        "attribution": "© OpenStreetMap contributors",
    })


@map_bp.route("/api/properties/map")
def api_property_map():
    """API lấy dữ liệu giá bất động sản thực tế & dự đoán AI toàn quốc hoặc theo khu vực."""
    province = request.args.get("province", "all").strip()
    district = request.args.get("district", "").strip()
    ward = request.args.get("ward", "").strip()
    property_type = request.args.get("property_type", "").strip()
    price_source = request.args.get("price_source", "dataset").strip()

    try:
        min_price = _parse_opt_float(request.args.get("min_price", ""))
        max_price = _parse_opt_float(request.args.get("max_price", ""))
        min_area = _parse_opt_float(request.args.get("min_area", ""))
        max_area = _parse_opt_float(request.args.get("max_area", ""))
        limit = int(request.args.get("limit", 500) or 500)
    except ValueError:
        return jsonify({"success": False, "error": "Tham số lọc giá/diện tích không hợp lệ."}), 400

    try:
        data = get_property_map_data(
            province=province,
            district=district,
            ward=ward,
            min_price=min_price,
            max_price=max_price,
            min_area=min_area,
            max_area=max_area,
            property_type=property_type,
            price_source=price_source,
            limit=limit,
        )
        return jsonify(data)
    except Exception as e:
        return jsonify({
            "success": False,
            "error": f"Lỗi truy vấn dữ liệu bản đồ: {e}",
            "items": [],
            "heatmap": [],
        }), 500


@map_bp.route("/api/properties/geo-stats")
def api_geo_stats():
    """API thống kê mật độ, giá Dataset thực tế và giá AI dự đoán theo khu vực."""
    province = request.args.get("province", "all").strip()
    district = request.args.get("district", "").strip()
    ward = request.args.get("ward", "").strip()
    property_type = request.args.get("property_type", "").strip()
    price_source = request.args.get("price_source", "dataset").strip()

    try:
        min_price = _parse_opt_float(request.args.get("min_price", ""))
        max_price = _parse_opt_float(request.args.get("max_price", ""))
        min_area = _parse_opt_float(request.args.get("min_area", ""))
        max_area = _parse_opt_float(request.args.get("max_area", ""))
    except ValueError:
        return jsonify({"success": False, "error": "Tham số lọc không hợp lệ."}), 400

    data = get_property_map_data(
        province=province,
        district=district,
        ward=ward,
        min_price=min_price,
        max_price=max_price,
        min_area=min_area,
        max_area=max_area,
        property_type=property_type,
        price_source=price_source,
    )

    stats = data.get("stats", {})
    return jsonify({
        "success": True,
        "province": data.get("province", province),
        "province_label": data.get("province_label", province),
        "district": data.get("district", district),
        "ward": data.get("ward", ward),
        "total_areas": stats.get("total_areas", 0),
        "total_properties": stats.get("total_listings", 0),
        "avg_price": stats.get("dataset_avg_price", 0),
        "avg_price_per_m2": stats.get("dataset_avg_ppm", 0),
        "ai_avg_price": stats.get("ai_avg_price", 0),
        "ai_avg_price_per_m2": stats.get("ai_avg_ppm", 0),
        "ai_diff_pct": stats.get("ai_diff_pct", 0),
        "stats": stats,
        "model_info": data.get("model_info", {}),
        "tiers": data.get("tiers", []),
    })
