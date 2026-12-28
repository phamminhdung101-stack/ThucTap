from pathlib import Path
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from backend.auth import authenticate_user, authenticate_admin, register_user
from backend.location_service import (
    get_active_location_catalog,
    StreetValidator,
    normalize_city,
    normalize_district,
    normalize_ward,
)
from backend.dataset_cache import get_cached_stats, get_cached_charts, get_cached_streets
from backend.predict import get_model_location_hierarchy
from backend.model_registry import get_active_model_entry, list_models

public_bp = Blueprint("public_views", __name__)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def _fmt_price_vnd(val: float) -> str:
    if not val or val <= 0:
        return "Chưa có dữ liệu"
    if val >= 1_000_000_000:
        return f"{val / 1_000_000_000:.2f} Tỷ VNĐ"
    if val >= 1_000_000:
        return f"{val / 1_000_000:.1f} Triệu VNĐ"
    return f"{val:,.0f} VNĐ"


@public_bp.route("/")
def index():
    from backend.data_service import get_admin_stats
    try:
        stats = get_admin_stats()
    except Exception:
        stats = {"total_houses": 0, "predictions": 0, "users": 0, "accuracy": "N/A"}

    ds_stats = get_cached_stats()
    ds_charts = get_cached_charts()
    active_entry = get_active_model_entry()
    all_models = list_models()

    # Map latest metrics per algorithm from real registry / comparison CSV
    algo_latest = {}
    for m in all_models:
        alg = m.get("algorithm")
        if alg and alg not in algo_latest:
            algo_latest[alg] = m

    model_accuracy = "N/A"
    if active_entry and active_entry.get("metrics", {}).get("accuracy") is not None:
        model_accuracy = str(active_entry["metrics"]["accuracy"])
    elif stats.get("accuracy") and stats["accuracy"] != "N/A":
        model_accuracy = str(stats["accuracy"]).replace("%", "").strip()

    # Số liệu thực tế từ dataset & MySQL (KHÔNG hardcode số giả)
    total_houses = int(ds_stats.get("sales_count") or stats.get("total_houses") or 0)
    db_houses = int(stats.get("total_houses") or 0)
    total_preds = int(stats.get("predictions") or 0)
    avg_price_formatted = _fmt_price_vnd(float(ds_stats.get("avg_price") or 0))

    return render_template(
        "index.html",
        model_accuracy=model_accuracy,
        total_houses=total_houses,
        db_houses=db_houses,
        total_preds=total_preds,
        avg_price_formatted=avg_price_formatted,
        models_count=3,
        stats=stats,
        ds_stats=ds_stats,
        ds_charts=ds_charts,
        active_model=active_entry,
        algo_latest=algo_latest,
    )


@public_bp.route("/register", methods=["GET", "POST"])
def register():
    if "user_id" in session:
        return redirect(url_for("user_views.predict"))
    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        confirm  = request.form["confirm_password"]
        fullname = request.form["fullname"].strip()
        email    = request.form["email"].strip()

        if len(password) < 6:
            flash("Mật khẩu phải có ít nhất 6 ký tự!", "error")
        elif password != confirm:
            flash("Mật khẩu không khớp!", "error")
        else:
            ok, msg = register_user(username, password, fullname, email)
            flash(msg, "success" if ok else "error")
            if ok:
                return redirect(url_for("public_views.login"))

    return render_template("register.html")


@public_bp.route("/login", methods=["GET", "POST"])
def login():
    if "user_id" in session:
        return redirect(url_for("user_views.predict"))
    if "admin" in session:
        return redirect(url_for("admin_views.admin_dashboard"))

    if request.method == "POST":
        username = request.form["username"].strip()
        password = request.form["password"]
        is_admin = request.form.get("is_admin")

        if is_admin:
            admin = authenticate_admin(username, password)
            if admin:
                session["admin"] = admin["username"]
                return redirect(url_for("admin_views.admin_dashboard"))
            else:
                flash("Sai tên đăng nhập hoặc mật khẩu quản trị!", "error")
        else:
            user = authenticate_user(username, password)
            if user:
                session["user_id"]  = user["id"]
                session["username"] = user["username"]
                session["fullname"] = user.get("fullname", user["username"])
                return redirect(url_for("user_views.predict"))
            else:
                flash("Sai tên đăng nhập hoặc mật khẩu!", "error")

    return render_template("login.html")


@public_bp.route("/logout")
def logout():
    session.clear()
    flash("Đã đăng xuất thành công.", "success")
    return redirect(url_for("public_views.index"))


@public_bp.route("/api/locations")
def api_locations():
    hierarchy = get_model_location_hierarchy()
    cities = hierarchy["cities"]
    wards_by_city = hierarchy["wards_by_city"]
    districts_by_city = hierarchy["districts_by_city"]
    wards_by_city_district = hierarchy["wards_by_city_district"]
    active_entry = get_active_model_entry()
    validator = StreetValidator()
    return jsonify({
        "success": bool(cities),
        "source": hierarchy["source"],
        "dataset_source": "database/dataset.csv",
        "model_id": hierarchy.get("model_id"),
        "trained_at": (active_entry or {}).get("trained_at"),
        "city_count": len(cities),
        "cities": cities,
        "locations": wards_by_city,
        "districts_by_city": districts_by_city,
        "wards_by_city_district": wards_by_city_district,
        "street_validation": {
            "active": validator.is_active,
            "message": (
                "Đã kích hoạt xác thực đường–phường." if validator.is_active else
                "Chưa bật xác thực đường–phường do tập dữ liệu chưa có danh mục đường có cấu trúc."
            )
        }
    })


@public_bp.route("/api/locations/cities")
def api_location_cities():
    hierarchy = get_model_location_hierarchy()
    cities = hierarchy["cities"]
    return jsonify({
        "success": bool(cities),
        "source": hierarchy["source"],
        "dataset_source": "database/dataset.csv",
        "model_id": hierarchy.get("model_id"),
        "city_count": len(cities),
        "cities": cities,
    })


@public_bp.route("/api/locations/districts")
def api_location_districts():
    city = request.args.get("city", "").strip()
    if not city:
        return jsonify({"success": False, "error": "Thiếu tham số city.", "districts": []}), 400
    hierarchy = get_model_location_hierarchy()
    d_map = hierarchy["districts_by_city"]
    canon_c = normalize_city(city)
    matched_city = next((c for c in d_map.keys() if c.lower() == canon_c.lower()), None)
    if not matched_city:
        return jsonify({"success": True, "city": canon_c or city, "districts": []})
    return jsonify({"success": True, "city": matched_city, "districts": d_map[matched_city]})


@public_bp.route("/api/locations/wards")
def api_location_wards():
    city = request.args.get("city", "").strip()
    district = request.args.get("district", "").strip()
    if not city:
        return jsonify({"success": False, "error": "Thiếu tham số city.", "wards": []}), 400

    hierarchy = get_model_location_hierarchy()
    canon_c = normalize_city(city)
    wcd = hierarchy["wards_by_city_district"]
    matched_city = next((c for c in wcd.keys() if c.lower() == canon_c.lower()), None)

    if district:
        if not matched_city:
            return jsonify({"success": True, "city": canon_c or city, "district": district, "wards": []})
        canon_d = normalize_district(district, matched_city)
        dist_map = wcd[matched_city]
        matched_dist = next((d for d in dist_map.keys() if d.lower() == canon_d.lower()), None)
        if not matched_dist:
            # Không fallback sang phường toàn thành phố để tránh lẫn phường của quận khác
            return jsonify({"success": True, "city": matched_city, "district": canon_d or district, "wards": []})
        return jsonify({"success": True, "city": matched_city, "district": matched_dist, "wards": dist_map[matched_dist]})

    wc = hierarchy["wards_by_city"]
    matched_wc_city = next((c for c in wc.keys() if c.lower() == canon_c.lower()), None)
    wards = wc[matched_wc_city] if matched_wc_city else []
    return jsonify({"success": True, "city": matched_wc_city or canon_c or city, "district": "", "wards": wards})


@public_bp.route("/api/locations/streets")
def api_location_streets():
    city = request.args.get("city", "").strip()
    district = request.args.get("district", "").strip()
    ward = request.args.get("ward", "").strip()
    if not city or not district:
        return jsonify({"success": True, "city": city, "district": district, "ward": ward, "streets": []})
    canon_c = normalize_city(city)
    canon_d = normalize_district(district, canon_c)
    norm_w = normalize_ward(ward)
    streets = get_cached_streets(canon_c, canon_d, norm_w)
    return jsonify({
        "success": True,
        "city": canon_c or city,
        "district": canon_d or district,
        "ward": norm_w,
        "streets": streets,
    })
