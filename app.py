import os
import sys
from pathlib import Path
from flask import Flask

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

ROOT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_DIR))

app = Flask(
    __name__,
    template_folder="frontend/templates",
    static_folder="frontend/static",
)

app.secret_key = os.environ.get("SECRET_KEY", "houseai-secret-2024-change-in-prod")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 3600  # Cache static CSS/JS 1 giờ

from backend.connect_db import init_db
try:
    init_db()
except Exception as e:
    print(f"[WARN] DB init failed: {e}")

# Preload mô hình AI & bộ đệm thống kê một lần khi khởi động server
from backend.predict import load_model
try:
    _loaded_bundle = load_model()
    print(f"[INFO] Preloaded active AI model: {_loaded_bundle.get('algorithm')} ({_loaded_bundle.get('model_id', 'legacy')})")
except Exception as e:
    print(f"[WARN] AI model preload skipped/failed: {e}")

from backend.dataset_cache import get_dataset_cache
try:
    get_dataset_cache()
    print("[INFO] Dataset cache ready.")
except Exception as e:
    print(f"[WARN] Dataset cache init failed: {e}")


@app.context_processor
def inject_active_model():
    """Truyền thông tin mô hình AI đang hoạt động vào mọi template (topbar/header/footer)."""
    from backend.model_registry import get_active_model_entry, get_algorithm_display
    entry = get_active_model_entry()
    if entry:
        return {
            "active_model_info": {
                "model_id": entry.get("model_id"),
                "algorithm": entry.get("algorithm"),
                "algorithm_display": entry.get("algorithm_display") or get_algorithm_display(entry.get("algorithm", "")),
                "accuracy": (entry.get("metrics") or {}).get("accuracy"),
                "trained_at": entry.get("trained_at"),
                "status": "active",
            }
        }
    return {
        "active_model_info": {
            "model_id": None,
            "algorithm": None,
            "algorithm_display": "Chưa kích hoạt mô hình",
            "accuracy": None,
            "trained_at": None,
            "status": "missing",
        }
    }


from backend.routes import register_routes
register_routes(app)


@app.after_request
def disable_api_cache(response):
    """Đảm bảo trình duyệt không giữ cache cũ cho dữ liệu API sau khi Training lại."""
    from flask import request
    if request.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
    return response


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False, host="0.0.0.0", port=5000)
