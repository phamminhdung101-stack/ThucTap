import csv
from pathlib import Path
from functools import wraps
from flask import Blueprint, render_template, request, redirect, url_for, flash, session, jsonify
from backend.predict import reload_model
from backend.data_service import (
    add_house, delete_house, get_admin_stats,
    get_all_houses, get_house, get_recent_predictions, update_house
)
from backend.dataset_cache import get_cached_stats, get_cached_locations
from backend.model_registry import (
    list_models,
    get_active_model_entry,
    activate_model,
    get_training_history,
)

admin_bp = Blueprint("admin_views", __name__)
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
COMPARISON_PATH = ROOT_DIR / "models" / "model_comparison.csv"


def admin_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "admin" not in session:
            flash("Yêu cầu quyền Quản trị viên!", "error")
            return redirect(url_for("public_views.login"))
        return f(*args, **kwargs)
    return decorated


def _read_comparison_rows() -> list[dict]:
    if not COMPARISON_PATH.exists():
        return []
    rows = []
    try:
        with COMPARISON_PATH.open("r", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
    except Exception:
        return []
    return rows


@admin_bp.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    stats        = get_admin_stats()
    recent_preds = get_recent_predictions(limit=8)
    model_report = ""
    report_path  = ROOT_DIR / "models" / "model_report.txt"
    if report_path.exists():
        model_report = report_path.read_text(encoding="utf-8")
    active_model = get_active_model_entry()
    return render_template(
        "admin/dashboard.html",
        stats=stats,
        recent_preds=recent_preds,
        model_report=model_report,
        active_model=active_model,
    )


@admin_bp.route("/admin/houses")
@admin_required
def admin_houses():
    search   = request.args.get("search", "").strip()
    page     = max(1, int(request.args.get("page", 1) or 1))
    per_page = 15
    houses, total = get_all_houses(search=search, page=page, per_page=per_page)
    return render_template(
        "admin/houses.html",
        houses=houses, total=total,
        page=page, per_page=per_page, search=search,
    )


@admin_bp.route("/admin/houses/add", methods=["GET", "POST"])
@admin_required
def admin_houses_add():
    if request.method == "POST":
        add_house(request.form.to_dict())
        flash("Đã thêm dữ liệu nhà thành công!", "success")
        return redirect(url_for("admin_views.admin_houses"))
    locs = get_cached_locations()
    cities = locs.get("cities", [])
    return render_template("admin/house_form.html", house=None, action="add", cities=cities)


@admin_bp.route("/admin/houses/edit/<int:house_id>", methods=["GET", "POST"])
@admin_required
def admin_houses_edit(house_id):
    house = get_house(house_id)
    if not house:
        flash("Không tìm thấy dữ liệu nhà!", "error")
        return redirect(url_for("admin_views.admin_houses"))
    if request.method == "POST":
        update_house(house_id, request.form.to_dict())
        flash("Đã cập nhật dữ liệu nhà!", "success")
        return redirect(url_for("admin_views.admin_houses"))
    locs = get_cached_locations()
    cities = locs.get("cities", [])
    return render_template("admin/house_form.html", house=house, action="edit", cities=cities)


@admin_bp.route("/admin/houses/delete/<int:house_id>")
@admin_required
def admin_houses_delete(house_id):
    delete_house(house_id)
    flash("Đã xóa dữ liệu nhà!", "success")
    return redirect(url_for("admin_views.admin_houses"))


@admin_bp.route("/admin/train", methods=["GET", "POST"])
@admin_required
def admin_train():
    train_results = None
    model_report  = ""
    report_path   = ROOT_DIR / "models" / "model_report.txt"

    if request.method == "POST":
        from backend.train_model import train as run_train
        try:
            algorithm = request.form.get("algorithm", "gradient_boosting").strip()
            test_size = float(request.form.get("test_size", 20)) / 100.0
            n_estimators = int(request.form.get("n_estimators", 200))
            max_depth = int(request.form.get("max_depth", 6))
            learning_rate = float(request.form.get("learning_rate", 0.08))
            min_samples_split = int(request.form.get("min_samples_split", 10))
            min_samples_leaf = int(request.form.get("min_samples_leaf", 4))
            mode = request.form.get("mode", "sale").strip()
            set_active = request.form.get("set_active", "1") == "1"

            train_results = run_train(
                algorithm=algorithm,
                test_size=test_size,
                n_estimators=n_estimators,
                max_depth=max_depth,
                learning_rate=learning_rate,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                mode=mode,
                set_active=set_active,
            )
            if set_active:
                reload_model()
            flash(
                f"Huấn luyện thành công mô hình {train_results.get('algorithm_display', algorithm)} "
                f"({train_results.get('city_count', 0)} Tỉnh/TP, {train_results.get('train_rows', 0):,} mẫu train, "
                f"R² log: {train_results.get('r2', 0):.4f}, MAE: {train_results.get('mae', 0)/1e6:,.1f} triệu VNĐ)!",
                "success",
            )
        except Exception as e:
            flash(f"Huấn luyện thất bại (mô hình đang hoạt động vẫn được giữ nguyên): {e}", "error")

    if report_path.exists():
        model_report = report_path.read_text(encoding="utf-8")

    # Đọc từ dataset_cache (<1ms) thay vì đọc lại CSV mỗi lần mở trang
    train_data = get_cached_stats()
    trained_models = list_models()
    active_model = get_active_model_entry()
    training_history = get_training_history(limit=15)
    comparison_rows = _read_comparison_rows()

    return render_template(
        "admin/train.html",
        train_results=train_results,
        model_report=model_report,
        train_data=train_data,
        trained_models=trained_models,
        active_model=active_model,
        training_history=training_history,
        comparison_rows=comparison_rows,
    )


@admin_bp.route("/admin/models/activate/<model_id>", methods=["POST"])
@admin_required
def admin_activate_model(model_id):
    try:
        entry = activate_model(model_id)
        reload_model()
        flash(f"Đã chuyển sang sử dụng mô hình {entry['algorithm_display']} ({model_id}).", "success")
    except Exception as e:
        flash(f"Không thể kích hoạt mô hình: {e}", "error")
    return redirect(url_for("admin_views.admin_train"))


@admin_bp.route("/api/admin/models")
@admin_required
def api_admin_models():
    return jsonify({
        "success": True,
        "dataset_source": "database/dataset.csv",
        "dataset_stats": get_cached_stats(),
        "active_model": get_active_model_entry(),
        "models": list_models(),
        "training_history": get_training_history(limit=20),
    })


@admin_bp.route("/admin/model")
@admin_required
def admin_model():
    return redirect(url_for("admin_views.admin_train"))
