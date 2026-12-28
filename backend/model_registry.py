"""
model_registry.py — Quản lý vòng đời và lịch sử các mô hình Machine Learning đã huấn luyện.

Chức năng:
- Lưu mỗi mô hình vào models/registry/<model_id>.pkl (không ghi đè mô hình khác).
- Lưu siêu dữ liệu vào models/model_registry.json: thuật toán, tham số, thời gian train,
  MAE, RMSE, R² (log & thực), phiên bản scikit-learn, trạng thái (active / inactive).
- Chuyển đổi mô hình đang hoạt động (activate_model) an toàn và đồng bộ.
- Đảm bảo không tự ý fallback sang thuật toán khác nếu mô hình bị lỗi hoặc không tồn tại.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
REGISTRY_DIR = MODELS_DIR / "registry"
REGISTRY_JSON = MODELS_DIR / "model_registry.json"
LEGACY_MODEL_PATH = MODELS_DIR / "trained_model.pkl"
REPORT_PATH = MODELS_DIR / "model_report.txt"

ALGORITHM_DISPLAY = {
    "linear_regression": "Linear Regression",
    "random_forest": "Random Forest",
    "gradient_boosting": "Gradient Boosting",
    "ridge": "Ridge Regression",
}


def get_algorithm_display(algorithm: str) -> str:
    return ALGORITHM_DISPLAY.get(algorithm, str(algorithm).replace("_", " ").title())


def _default_registry() -> dict[str, Any]:
    return {"active_model_id": None, "models": [], "training_history": []}


def load_registry() -> dict[str, Any]:
    if not REGISTRY_JSON.exists():
        return _default_registry()
    try:
        data = json.loads(REGISTRY_JSON.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("models"), list):
            if not isinstance(data.get("training_history"), list):
                data["training_history"] = []
            return data
    except Exception as exc:
        print(f"[WARN] Failed to read model registry: {exc}")
    return _default_registry()


def save_registry(registry: dict[str, Any]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".model_registry.", suffix=".tmp", dir=MODELS_DIR)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp_path, REGISTRY_JSON)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def list_models() -> list[dict[str, Any]]:
    reg = load_registry()
    active_id = reg.get("active_model_id")
    models = []
    for m in reg.get("models", []):
        entry = dict(m)
        entry["status"] = "active" if entry.get("model_id") == active_id else "inactive"
        entry["file_exists"] = (ROOT_DIR / entry.get("file_path", "")).exists() if entry.get("file_path") else False
        models.append(entry)
    models.sort(key=lambda x: x.get("trained_at", ""), reverse=True)
    return models


def get_active_model_entry() -> dict[str, Any] | None:
    reg = load_registry()
    active_id = reg.get("active_model_id")
    if not active_id:
        return None
    for m in reg.get("models", []):
        if m.get("model_id") == active_id:
            entry = dict(m)
            entry["status"] = "active"
            entry["file_exists"] = (ROOT_DIR / entry.get("file_path", "")).exists() if entry.get("file_path") else False
            return entry
    return None


def get_active_model_path() -> Path:
    entry = get_active_model_entry()
    if entry and entry.get("file_path"):
        p = ROOT_DIR / entry["file_path"]
        return p
    return LEGACY_MODEL_PATH


def register_model(
    model_id: str,
    file_path: Path,
    metadata: dict[str, Any],
    set_active: bool = True,
) -> dict[str, Any]:
    """Thêm một mô hình vừa huấn luyện vào registry và tùy chọn đặt làm mô hình active."""
    reg = load_registry()
    rel_path = str(Path(file_path).resolve().relative_to(ROOT_DIR.resolve())).replace("\\", "/")

    entry = {
        "model_id": model_id,
        "algorithm": metadata["algorithm"],
        "algorithm_display": get_algorithm_display(metadata["algorithm"]),
        "mode": metadata.get("mode", "sale"),
        "params": metadata.get("params", {}),
        "trained_at": metadata.get("trained_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S")),
        "train_duration_sec": metadata.get("train_duration_sec"),
        "metrics": metadata.get("metrics", {}),
        "features": metadata.get("features", []),
        "sklearn_version": metadata.get("sklearn_version", ""),
        "numpy_version": metadata.get("numpy_version", ""),
        "python_version": metadata.get("python_version", ""),
        "file_path": rel_path,
        "status": "active" if set_active else "inactive",
        "training_status": "success",
        "training_region": metadata.get("training_region", ""),
        "city_count": int(metadata.get("city_count", 0)),
        "district_count": int(metadata.get("district_count", 0)),
        "ward_count": int(metadata.get("ward_count", 0)),
        "dataset_source": "database/dataset.csv",
    }

    # Replace if same id exists, else append
    reg["models"] = [m for m in reg["models"] if m.get("model_id") != model_id]
    reg["models"].append(entry)

    # Record success in training_history (cap to last 30 records)
    hist_entry = {
        "model_id": model_id,
        "algorithm": entry["algorithm"],
        "algorithm_display": entry["algorithm_display"],
        "mode": entry["mode"],
        "trained_at": entry["trained_at"],
        "train_duration_sec": entry["train_duration_sec"],
        "status": "success",
        "city_count": entry["city_count"],
        "district_count": entry["district_count"],
        "ward_count": entry["ward_count"],
        "train_rows": (entry["metrics"] or {}).get("train_rows", 0),
        "cleaned_rows": (entry["metrics"] or {}).get("cleaned_rows", 0),
        "mae": (entry["metrics"] or {}).get("mae", 0),
        "rmse": (entry["metrics"] or {}).get("rmse", 0),
        "r2_price": (entry["metrics"] or {}).get("r2_price", 0),
        "r2_log": (entry["metrics"] or {}).get("r2_log", 0),
        "error": "",
    }
    reg["training_history"].append(hist_entry)
    reg["training_history"] = reg["training_history"][-30:]

    if set_active:
        reg["active_model_id"] = model_id
        for m in reg["models"]:
            m["status"] = "active" if m.get("model_id") == model_id else "inactive"
        # Sync legacy trained_model.pkl atomically for backward compatibility
        if Path(file_path).exists():
            tmp_copy = LEGACY_MODEL_PATH.with_suffix(".copy.tmp")
            shutil.copy2(file_path, tmp_copy)
            os.replace(tmp_copy, LEGACY_MODEL_PATH)

    save_registry(reg)
    return entry


def record_training_failure(
    algorithm: str,
    mode: str,
    params: dict[str, Any] | None,
    error_message: str,
    duration_sec: float | None = None,
) -> dict[str, Any]:
    """Ghi nhận lần Training thất bại mà KHÔNG thay đổi mô hình đang hoạt động."""
    reg = load_registry()
    hist_entry = {
        "model_id": "",
        "algorithm": algorithm,
        "algorithm_display": get_algorithm_display(algorithm),
        "mode": mode,
        "params": params or {},
        "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "train_duration_sec": duration_sec,
        "status": "failed",
        "city_count": 0,
        "district_count": 0,
        "ward_count": 0,
        "train_rows": 0,
        "cleaned_rows": 0,
        "mae": 0,
        "rmse": 0,
        "r2_price": 0,
        "r2_log": 0,
        "error": str(error_message)[:500],
    }
    reg["training_history"].append(hist_entry)
    reg["training_history"] = reg["training_history"][-30:]
    save_registry(reg)
    return hist_entry


def get_training_history(limit: int = 15) -> list[dict[str, Any]]:
    """Trả về lịch sử các lần Training (thành công và thất bại), mới nhất lên đầu."""
    reg = load_registry()
    hist = list(reg.get("training_history", []))
    hist.reverse()
    return hist[:limit]


def write_model_report_from_entry(entry: dict[str, Any]) -> None:
    """Cập nhật models/model_report.txt đồng bộ với mô hình đang active."""
    m = entry.get("metrics", {})
    params = entry.get("params", {})
    params_str = ", ".join(f"{k}={v}" for k, v in params.items()) if params else "Mặc định"
    report = "\n".join([
        "=" * 58,
        "  HOUSE PRICE AI — BÁO CÁO MÔ HÌNH ĐANG HOẠT ĐỘNG",
        "=" * 58,
        f"Mã mô hình            : {entry.get('model_id')}",
        f"Thời gian huấn luyện  : {entry.get('trained_at')}",
        f"Phạm vi dữ liệu       : {entry.get('training_region', 'N/A')}",
        f"Thuật toán            : {entry.get('algorithm')} ({entry.get('algorithm_display')})",
        f"Tham số cấu hình      : {params_str}",
        f"Chế độ                : {'Giá bán' if entry.get('mode') == 'sale' else ('Giá thuê' if entry.get('mode') == 'rent' else 'Tất cả')}",
        f"Phương pháp chia      : {m.get('split_method', 'time')} (test {int(float(m.get('test_size', 0.2)) * 100)}%)",
        f"Dữ liệu gốc           : {m.get('original_rows', 0):,} bản ghi",
        f"Dữ liệu sau làm sạch  : {m.get('cleaned_rows', 0):,} bản ghi",
        f"Trùng lặp đã loại bỏ  : {m.get('duplicates_removed', 0):,} bản ghi",
        f"Tập train             : {m.get('train_rows', 0):,} mẫu",
        f"Tập test              : {m.get('test_rows', 0):,} mẫu",
        f"Số đặc trưng đầu vào  : {len(entry.get('features', []))}",
        f"Phiên bản sklearn     : {entry.get('sklearn_version', 'N/A')}",
        "-" * 58,
        f"R² giá log (test)     : {m.get('r2_log', 0):.4f}",
        f"R² giá thực (test)    : {m.get('r2_price', 0):.4f}",
        f"R² giá log (train)    : {m.get('train_r2_log', 0):.4f}",
        f"Điểm R² log quy đổi   : {m.get('accuracy', 0)}% (không phải accuracy phân loại)",
        f"MAE (test)            : {m.get('mae', 0) / 1_000_000:,.1f} triệu VNĐ",
        f"RMSE (test)           : {m.get('rmse', 0) / 1_000_000:,.1f} triệu VNĐ",
        f"MAPE / sMAPE (test)   : {m.get('mape', 0):.2f}% / {m.get('smape', 0):.2f}%",
        f"Mean Bias (test)      : {m.get('bias_pct', 0):+.2f}% (Smearing: {m.get('smearing_factor', 1.0):.4f})",
        f"Tỷ lệ thấp / cao      : {m.get('underpredict_rate', 0):.1f}% / {m.get('overpredict_rate', 0):.1f}%",
        "=" * 58,
    ])
    REPORT_PATH.write_text(report, encoding="utf-8")


def activate_model(model_id: str) -> dict[str, Any]:
    """Đặt một mô hình đã huấn luyện làm mô hình đang hoạt động."""
    reg = load_registry()
    target = next((m for m in reg["models"] if m.get("model_id") == model_id), None)
    if not target:
        raise FileNotFoundError(f"Không tìm thấy mô hình có mã '{model_id}' trong registry.")

    model_file = ROOT_DIR / target.get("file_path", "")
    if not model_file.exists():
        raise FileNotFoundError(
            f"File mô hình '{target.get('file_path')}' không tồn tại trên đĩa."
        )

    reg["active_model_id"] = model_id
    for m in reg["models"]:
        m["status"] = "active" if m.get("model_id") == model_id else "inactive"
    save_registry(reg)

    # Sync legacy trained_model.pkl
    tmp_copy = LEGACY_MODEL_PATH.with_suffix(".copy.tmp")
    shutil.copy2(model_file, tmp_copy)
    os.replace(tmp_copy, LEGACY_MODEL_PATH)

    # Sync report
    write_model_report_from_entry(target)
    return dict(target)
