"""
Module xử lý dữ liệu Bản đồ Bất động sản Toàn quốc & Dự đoán AI theo lô (Real Estate Map & Batch AI Service)
HousePrice AI Platform

Cải tiến:
- Hỗ trợ ĐẦY ĐỦ 46/46 tỉnh/thành phố và 180/180 quận/huyện có trong database/dataset.csv.
- Tọa độ 100% là trung tâm hành chính chính thức (KHÔNG tạo tọa độ ngẫu nhiên, KHÔNG sụp cả tỉnh vào 1 điểm giả).
- Phân biệt rạch ròi giữa:
    (A) Giá rao bán thực tế từ Dataset (database/dataset.csv)
    (B) Giá AI dự đoán từ mô hình Machine Learning đang hoạt động (batch prediction)
- Tự động cache tại models/map_ai_cache.json theo chữ ký (dataset_size, dataset_mtime_ns, active_model_id, sklearn_version).
  Khi dataset thay đổi hoặc Admin đổi/train lại mô hình, cache tự động làm mới mà không cần sửa code.
- Hỗ trợ đầy đủ bộ lọc: toàn quốc/tỉnh/quận/phường, khoảng giá, khoảng diện tích, loại hình BĐS, nguồn giá (dataset/ai/both).
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn

from backend.dataset_cache import DATASET_PATH, _dataset_signature
from backend.location_service import (
    normalize_city,
    normalize_district,
    normalize_ward,
    normalize_direction,
    natural_sort_key,
)
from backend.model_registry import get_active_model_entry, get_algorithm_display

ROOT_DIR = Path(__file__).resolve().parent.parent
GEOCODE_CACHE_PATH = ROOT_DIR / "models" / "geocode_cache.json"
MAP_AI_CACHE_PATH = ROOT_DIR / "models" / "map_ai_cache.json"

MAP_CACHE_VERSION = 2
SAMPLE_PER_DISTRICT = 30
MAX_WARDS_PER_DISTRICT = 20

_MAP_CACHE_LOCK = threading.Lock()
_MAP_MEM_CACHE: dict[str, Any] | None = None
_MAP_MEM_SIG: tuple[Any, ...] | None = None

RENT_PATTERN = (
    r"cho thuê|cần thuê|tìm thuê|thuê nhà|thuê nguyên căn|"
    r"\bcho thue\b|\bcan thue\b|\btim thue\b|\bthue nha\b|"
    r"/tháng|/thang|mỗi tháng|moi thang|per month"
)

# Trung tâm toàn quốc (Việt Nam)
NATIONWIDE_CENTER = {"lat": 16.0544, "lng": 106.8, "zoom": 6}

# Tọa độ trung tâm hành chính chính thức của TOÀN BỘ 46 Tỉnh/Thành phố có trong dataset.csv
PROVINCE_CENTERS: dict[str, dict[str, Any]] = {
    "Tp Hồ Chí Minh": {"lat": 10.8231, "lng": 106.6297, "zoom": 11},
    "Hà Nội": {"lat": 21.0285, "lng": 105.8542, "zoom": 11},
    "Đà Nẵng": {"lat": 16.0544, "lng": 108.2022, "zoom": 12},
    "Bình Dương": {"lat": 11.0531, "lng": 106.6519, "zoom": 10},
    "Đồng Nai": {"lat": 10.9574, "lng": 107.0189, "zoom": 10},
    "Long An": {"lat": 10.6562, "lng": 106.4250, "zoom": 10},
    "Cần Thơ": {"lat": 10.0342, "lng": 105.7797, "zoom": 11},
    "Bà Rịa - Vũng Tàu": {"lat": 10.4910, "lng": 107.1846, "zoom": 10},
    "Đắk Lắk": {"lat": 12.6667, "lng": 108.0500, "zoom": 10},
    "Lâm Đồng": {"lat": 11.9404, "lng": 108.4583, "zoom": 9},
    "Quảng Nam": {"lat": 15.6569, "lng": 108.3270, "zoom": 10},
    "Khánh Hòa": {"lat": 12.2388, "lng": 109.1967, "zoom": 10},
    "Hải Phòng": {"lat": 20.8449, "lng": 106.6881, "zoom": 11},
    "Tây Ninh": {"lat": 11.3100, "lng": 106.0983, "zoom": 10},
    "Tiền Giang": {"lat": 10.3600, "lng": 106.3600, "zoom": 10},
    "Bình Thuận": {"lat": 10.9289, "lng": 108.1021, "zoom": 9},
    "Bình Định": {"lat": 13.7820, "lng": 109.2197, "zoom": 10},
    "Vĩnh Long": {"lat": 10.2537, "lng": 105.9722, "zoom": 11},
    "Kiên Giang": {"lat": 10.0125, "lng": 105.0809, "zoom": 9},
    "Thanh Hóa": {"lat": 19.8067, "lng": 105.7852, "zoom": 10},
    "Quảng Ninh": {"lat": 20.9599, "lng": 107.0425, "zoom": 10},
    "Đồng Tháp": {"lat": 10.4602, "lng": 105.6329, "zoom": 10},
    "Bến Tre": {"lat": 10.2434, "lng": 106.3756, "zoom": 11},
    "Phú Yên": {"lat": 13.0955, "lng": 109.3209, "zoom": 10},
    "Hậu Giang": {"lat": 9.7845, "lng": 105.4701, "zoom": 11},
    "Quảng Ngãi": {"lat": 15.1214, "lng": 108.8044, "zoom": 10},
    "Thừa Thiên Huế": {"lat": 16.4637, "lng": 107.5909, "zoom": 11},
    "Trà Vinh": {"lat": 9.9347, "lng": 106.3453, "zoom": 11},
    "Nghệ An": {"lat": 18.6796, "lng": 105.6813, "zoom": 10},
    "Quảng Trị": {"lat": 16.8163, "lng": 107.1003, "zoom": 11},
    "Thái Nguyên": {"lat": 21.5672, "lng": 105.8252, "zoom": 11},
    "An Giang": {"lat": 10.3864, "lng": 105.4352, "zoom": 11},
    "Hải Dương": {"lat": 20.9373, "lng": 106.3146, "zoom": 11},
    "Sóc Trăng": {"lat": 9.6025, "lng": 105.9739, "zoom": 11},
    "Hà Nam": {"lat": 20.5411, "lng": 105.9229, "zoom": 11},
    "Bình Phước": {"lat": 11.4184, "lng": 106.6213, "zoom": 10},
    "Thái Bình": {"lat": 20.4463, "lng": 106.3366, "zoom": 11},
    "Hòa Bình": {"lat": 20.8172, "lng": 105.3376, "zoom": 11},
    "Ninh Thuận": {"lat": 11.5643, "lng": 108.9886, "zoom": 11},
    "Bắc Ninh": {"lat": 21.1861, "lng": 106.0763, "zoom": 11},
    "Bạc Liêu": {"lat": 9.2940, "lng": 105.7216, "zoom": 10},
    "Đắk Nông": {"lat": 12.4533, "lng": 107.6246, "zoom": 10},
    "Lào Cai": {"lat": 22.5389, "lng": 104.2877, "zoom": 10},
    "Ninh Bình": {"lat": 20.2506, "lng": 105.9745, "zoom": 11},
    "Gia Lai": {"lat": 13.9833, "lng": 108.0000, "zoom": 11},
    "Hưng Yên": {"lat": 20.9469, "lng": 105.9369, "zoom": 11},
}

# Tọa độ trung tâm hành chính chính thức của TOÀN BỘ 180 Quận/Huyện/TX/TP trực thuộc trong dataset.csv
OFFICIAL_DISTRICT_COORDS: dict[tuple[str, str], dict[str, float]] = {
    # --- 1. TP. HỒ CHÍ MINH (22) ---
    ("Tp Hồ Chí Minh", "Quận 1"): {"lat": 10.7769, "lng": 106.7009},
    ("Tp Hồ Chí Minh", "Quận 2"): {"lat": 10.7872, "lng": 106.7498},
    ("Tp Hồ Chí Minh", "Quận 3"): {"lat": 10.7844, "lng": 106.6844},
    ("Tp Hồ Chí Minh", "Quận 4"): {"lat": 10.7578, "lng": 106.7012},
    ("Tp Hồ Chí Minh", "Quận 5"): {"lat": 10.7540, "lng": 106.6634},
    ("Tp Hồ Chí Minh", "Quận 6"): {"lat": 10.7481, "lng": 106.6352},
    ("Tp Hồ Chí Minh", "Quận 7"): {"lat": 10.7340, "lng": 106.7218},
    ("Tp Hồ Chí Minh", "Quận 8"): {"lat": 10.7241, "lng": 106.6286},
    ("Tp Hồ Chí Minh", "Quận 9"): {"lat": 10.8428, "lng": 106.8286},
    ("Tp Hồ Chí Minh", "Quận 10"): {"lat": 10.7672, "lng": 106.6669},
    ("Tp Hồ Chí Minh", "Quận 11"): {"lat": 10.7629, "lng": 106.6504},
    ("Tp Hồ Chí Minh", "Quận 12"): {"lat": 10.8672, "lng": 106.6413},
    ("Tp Hồ Chí Minh", "Quận Bình Thạnh"): {"lat": 10.8106, "lng": 106.6984},
    ("Tp Hồ Chí Minh", "Quận Bình Tân"): {"lat": 10.7654, "lng": 106.6038},
    ("Tp Hồ Chí Minh", "Quận Gò Vấp"): {"lat": 10.8388, "lng": 106.6653},
    ("Tp Hồ Chí Minh", "Quận Phú Nhuận"): {"lat": 10.7992, "lng": 106.6803},
    ("Tp Hồ Chí Minh", "Quận Tân Bình"): {"lat": 10.8015, "lng": 106.6526},
    ("Tp Hồ Chí Minh", "Quận Tân Phú"): {"lat": 10.7901, "lng": 106.6280},
    ("Tp Hồ Chí Minh", "Thành phố Thủ Đức"): {"lat": 10.8494, "lng": 106.7719},
    ("Tp Hồ Chí Minh", "Huyện Bình Chánh"): {"lat": 10.6874, "lng": 106.5939},
    ("Tp Hồ Chí Minh", "Huyện Hóc Môn"): {"lat": 10.8841, "lng": 106.5925},
    ("Tp Hồ Chí Minh", "Huyện Củ Chi"): {"lat": 11.0067, "lng": 106.5132},
    ("Tp Hồ Chí Minh", "Huyện Nhà Bè"): {"lat": 10.6953, "lng": 106.7323},
    ("Tp Hồ Chí Minh", "Huyện Cần Giờ"): {"lat": 10.4114, "lng": 106.9546},

    # --- 2. BÌNH DƯƠNG (9) ---
    ("Bình Dương", "Thành phố Thuận An"): {"lat": 10.9036, "lng": 106.7024},
    ("Bình Dương", "Thành phố Dĩ An"): {"lat": 10.9068, "lng": 106.7695},
    ("Bình Dương", "Thành phố Thủ Dầu Một"): {"lat": 10.9805, "lng": 106.6519},
    ("Bình Dương", "Thị xã Tân Uyên"): {"lat": 11.0694, "lng": 106.7994},
    ("Bình Dương", "Thị xã Bến Cát"): {"lat": 11.1489, "lng": 106.5973},
    ("Bình Dương", "Huyện Bắc Tân Uyên"): {"lat": 11.1436, "lng": 106.8505},
    ("Bình Dương", "Huyện Phú Giáo"): {"lat": 11.2886, "lng": 106.7878},
    ("Bình Dương", "Huyện Bàu Bàng"): {"lat": 11.2584, "lng": 106.6331},
    ("Bình Dương", "Huyện Dầu Tiếng"): {"lat": 11.2833, "lng": 106.3667},

    # --- 3. ĐÀ NẴNG (7) ---
    ("Đà Nẵng", "Quận Hải Châu"): {"lat": 16.0544, "lng": 108.2208},
    ("Đà Nẵng", "Quận Thanh Khê"): {"lat": 16.0618, "lng": 108.1884},
    ("Đà Nẵng", "Quận Sơn Trà"): {"lat": 16.0825, "lng": 108.2433},
    ("Đà Nẵng", "Quận Ngũ Hành Sơn"): {"lat": 16.0028, "lng": 108.2505},
    ("Đà Nẵng", "Quận Liên Chiểu"): {"lat": 16.0898, "lng": 108.1442},
    ("Đà Nẵng", "Quận Cẩm Lệ"): {"lat": 16.0178, "lng": 108.1994},
    ("Đà Nẵng", "Huyện Hòa Vang"): {"lat": 15.9922, "lng": 108.1250},

    # --- 4. ĐỒNG NAI (9) ---
    ("Đồng Nai", "Thành phố Biên Hòa"): {"lat": 10.9574, "lng": 106.8427},
    ("Đồng Nai", "Huyện Vĩnh Cửu"): {"lat": 11.1583, "lng": 107.0167},
    ("Đồng Nai", "Huyện Trảng Bom"): {"lat": 10.9522, "lng": 107.0078},
    ("Đồng Nai", "Huyện Nhơn Trạch"): {"lat": 10.7177, "lng": 106.8891},
    ("Đồng Nai", "Huyện Long Thành"): {"lat": 10.7850, "lng": 106.9524},
    ("Đồng Nai", "Thành phố Long Khánh"): {"lat": 10.9355, "lng": 107.2439},
    ("Đồng Nai", "Huyện Định Quán"): {"lat": 11.2044, "lng": 107.3510},
    ("Đồng Nai", "Huyện Cẩm Mỹ"): {"lat": 10.8167, "lng": 107.2667},
    ("Đồng Nai", "Huyện Thống Nhất"): {"lat": 10.9317, "lng": 107.1292},

    # --- 5. HÀ NỘI (24) ---
    ("Hà Nội", "Quận Ba Đình"): {"lat": 21.0341, "lng": 105.8242},
    ("Hà Nội", "Quận Hoàn Kiếm"): {"lat": 21.0285, "lng": 105.8542},
    ("Hà Nội", "Quận Tây Hồ"): {"lat": 21.0715, "lng": 105.8230},
    ("Hà Nội", "Quận Long Biên"): {"lat": 21.0362, "lng": 105.8927},
    ("Hà Nội", "Quận Cầu Giấy"): {"lat": 21.0313, "lng": 105.7938},
    ("Hà Nội", "Quận Đống Đa"): {"lat": 21.0181, "lng": 105.8299},
    ("Hà Nội", "Quận Hai Bà Trưng"): {"lat": 21.0090, "lng": 105.8569},
    ("Hà Nội", "Quận Hoàng Mai"): {"lat": 20.9765, "lng": 105.8445},
    ("Hà Nội", "Quận Thanh Xuân"): {"lat": 20.9937, "lng": 105.8117},
    ("Hà Nội", "Quận Nam Từ Liêm"): {"lat": 21.0125, "lng": 105.7661},
    ("Hà Nội", "Quận Bắc Từ Liêm"): {"lat": 21.0633, "lng": 105.7626},
    ("Hà Nội", "Quận Hà Đông"): {"lat": 20.9632, "lng": 105.7656},
    ("Hà Nội", "Huyện Gia Lâm"): {"lat": 21.0189, "lng": 105.9410},
    ("Hà Nội", "Huyện Hoài Đức"): {"lat": 21.0419, "lng": 105.7026},
    ("Hà Nội", "Huyện Mê Linh"): {"lat": 21.1822, "lng": 105.7167},
    ("Hà Nội", "Huyện Đông Anh"): {"lat": 21.1376, "lng": 105.8473},
    ("Hà Nội", "Huyện Sóc Sơn"): {"lat": 21.2581, "lng": 105.8492},
    ("Hà Nội", "Huyện Thạch Thất"): {"lat": 21.0327, "lng": 105.5698},
    ("Hà Nội", "Huyện Mỹ Đức"): {"lat": 20.6914, "lng": 105.7440},
    ("Hà Nội", "Huyện Chương Mỹ"): {"lat": 20.9228, "lng": 105.6989},
    ("Hà Nội", "Huyện Đan Phượng"): {"lat": 21.0872, "lng": 105.6675},
    ("Hà Nội", "Thị xã Sơn Tây"): {"lat": 21.1381, "lng": 105.5050},
    ("Hà Nội", "Huyện Quốc Oai"): {"lat": 20.9922, "lng": 105.6378},
    ("Hà Nội", "Huyện Ba Vì"): {"lat": 21.1981, "lng": 105.4197},

    # --- 6. LONG AN (9) ---
    ("Long An", "Huyện Đức Hòa"): {"lat": 10.8886, "lng": 106.3822},
    ("Long An", "Huyện Cần Giuộc"): {"lat": 10.6085, "lng": 106.6665},
    ("Long An", "Huyện Bến Lức"): {"lat": 10.6414, "lng": 106.4892},
    ("Long An", "Huyện Cần Đước"): {"lat": 10.5067, "lng": 106.5978},
    ("Long An", "Thành phố Tân An"): {"lat": 10.5359, "lng": 106.4136},
    ("Long An", "Huyện Tân Trụ"): {"lat": 10.5256, "lng": 106.5122},
    ("Long An", "Huyện Châu Thành"): {"lat": 10.4533, "lng": 106.5019},
    ("Long An", "Huyện Đức Huệ"): {"lat": 10.8750, "lng": 106.2667},
    ("Long An", "Huyện Thủ Thừa"): {"lat": 10.6042, "lng": 106.3958},

    # --- 7. CẦN THƠ (5) ---
    ("Cần Thơ", "Quận Ninh Kiều"): {"lat": 10.0342, "lng": 105.7875},
    ("Cần Thơ", "Quận Cái Răng"): {"lat": 10.0022, "lng": 105.7681},
    ("Cần Thơ", "Quận Bình Thủy"): {"lat": 10.0681, "lng": 105.7442},
    ("Cần Thơ", "Huyện Phong Điền"): {"lat": 9.9917, "lng": 105.6611},
    ("Cần Thơ", "Quận Ô Môn"): {"lat": 10.1144, "lng": 105.6228},

    # --- 8. BÀ RỊA - VŨNG TÀU (7) ---
    ("Bà Rịa - Vũng Tàu", "Thành phố Vũng Tàu"): {"lat": 10.3460, "lng": 107.0843},
    ("Bà Rịa - Vũng Tàu", "Thành phố Bà Rịa"): {"lat": 10.4962, "lng": 107.1684},
    ("Bà Rịa - Vũng Tàu", "Thị xã Phú Mỹ"): {"lat": 10.5944, "lng": 107.0517},
    ("Bà Rịa - Vũng Tàu", "Huyện Xuyên Mộc"): {"lat": 10.5389, "lng": 107.4014},
    ("Bà Rịa - Vũng Tàu", "Huyện Đất Đỏ"): {"lat": 10.4833, "lng": 107.2833},
    ("Bà Rịa - Vũng Tàu", "Huyện Châu Đức"): {"lat": 10.6486, "lng": 107.2469},
    ("Bà Rịa - Vũng Tàu", "Huyện Long Điền"): {"lat": 10.4686, "lng": 107.2119},

    # --- 9. ĐẮK LẮK (3) ---
    ("Đắk Lắk", "Thành phố Buôn Ma Thuột"): {"lat": 12.6667, "lng": 108.0500},
    ("Đắk Lắk", "Huyện Krông Pắc"): {"lat": 12.7106, "lng": 108.3125},
    ("Đắk Lắk", "Thị Xã Buôn Hồ"): {"lat": 12.9153, "lng": 108.2586},

    # --- 10. LÂM ĐỒNG (5) ---
    ("Lâm Đồng", "Thành phố Đà Lạt"): {"lat": 11.9404, "lng": 108.4583},
    ("Lâm Đồng", "Huyện Đức Trọng"): {"lat": 11.7358, "lng": 108.3742},
    ("Lâm Đồng", "Thành phố Bảo Lộc"): {"lat": 11.5479, "lng": 107.8077},
    ("Lâm Đồng", "Huyện Bảo Lâm"): {"lat": 11.6353, "lng": 107.7564},
    ("Lâm Đồng", "Huyện Di Linh"): {"lat": 11.5778, "lng": 108.0742},

    # --- 11. QUẢNG NAM (5) ---
    ("Quảng Nam", "Thị xã Điện Bàn"): {"lat": 15.8878, "lng": 108.2561},
    ("Quảng Nam", "Thành phố Hội An"): {"lat": 15.8801, "lng": 108.3380},
    ("Quảng Nam", "Huyện Phú Ninh"): {"lat": 15.5250, "lng": 108.4417},
    ("Quảng Nam", "Huyện Núi Thành"): {"lat": 15.4322, "lng": 108.6472},
    ("Quảng Nam", "Huyện Thăng Bình"): {"lat": 15.7397, "lng": 108.3669},

    # --- 12. KHÁNH HÒA (3) ---
    ("Khánh Hòa", "Thành phố Nha Trang"): {"lat": 12.2388, "lng": 109.1967},
    ("Khánh Hòa", "Huyện Diên Khánh"): {"lat": 12.2603, "lng": 109.0933},
    ("Khánh Hòa", "Thành phố Cam Ranh"): {"lat": 11.9214, "lng": 109.1591},

    # --- 13. HẢI PHÒNG (8) ---
    ("Hải Phòng", "Quận Lê Chân"): {"lat": 20.8449, "lng": 106.6789},
    ("Hải Phòng", "Quận Dương Kinh"): {"lat": 20.8053, "lng": 106.7167},
    ("Hải Phòng", "Huyện An Dương"): {"lat": 20.8617, "lng": 106.6094},
    ("Hải Phòng", "Huyện Thủy Nguyên"): {"lat": 20.9225, "lng": 106.6850},
    ("Hải Phòng", "Quận Hồng Bàng"): {"lat": 20.8611, "lng": 106.6714},
    ("Hải Phòng", "Quận Hải An"): {"lat": 20.8317, "lng": 106.7422},
    ("Hải Phòng", "Quận Ngô Quyền"): {"lat": 20.8542, "lng": 106.6967},
    ("Hải Phòng", "Huyện Kiến Thụy"): {"lat": 20.7519, "lng": 106.6661},

    # --- 14. TÂY NINH (5) ---
    ("Tây Ninh", "Thành phố Tây Ninh"): {"lat": 11.3100, "lng": 106.0983},
    ("Tây Ninh", "Huyện Trảng Bàng"): {"lat": 11.0350, "lng": 106.3536},
    ("Tây Ninh", "Huyện Gò Dầu"): {"lat": 11.0833, "lng": 106.2667},
    ("Tây Ninh", "Huyện Dương Minh Châu"): {"lat": 11.3489, "lng": 106.2389},
    ("Tây Ninh", "Huyện Châu Thành"): {"lat": 11.3078, "lng": 106.0469},

    # --- 15. TIỀN GIANG (3) ---
    ("Tiền Giang", "Thành phố Mỹ Tho"): {"lat": 10.3600, "lng": 106.3600},
    ("Tiền Giang", "Thị xã Gò Công"): {"lat": 10.3653, "lng": 106.6717},
    ("Tiền Giang", "Huyện Cái Bè"): {"lat": 10.3364, "lng": 106.0369},

    # --- 16. BÌNH THUẬN (4) ---
    ("Bình Thuận", "Thành phố Phan Thiết"): {"lat": 10.9289, "lng": 108.1021},
    ("Bình Thuận", "Thị xã La Gi"): {"lat": 10.6606, "lng": 107.7722},
    ("Bình Thuận", "Huyện Hàm Thuận Bắc"): {"lat": 11.0558, "lng": 108.1244},
    ("Bình Thuận", "Huyện Bắc Bình"): {"lat": 11.2028, "lng": 108.3886},

    # --- 17. BÌNH ĐỊNH (4) ---
    ("Bình Định", "Thành phố Qui Nhơn"): {"lat": 13.7820, "lng": 109.2197},
    ("Bình Định", "Huyện Tuy Phước"): {"lat": 13.8350, "lng": 109.1642},
    ("Bình Định", "Thị xã An Nhơn"): {"lat": 13.8894, "lng": 109.1069},
    ("Bình Định", "Huyện Phù Mỹ"): {"lat": 14.1714, "lng": 109.0497},

    # --- 18. VĨNH LONG (2) ---
    ("Vĩnh Long", "Thành phố Vĩnh Long"): {"lat": 10.2537, "lng": 105.9722},
    ("Vĩnh Long", "Huyện Bình Tân"): {"lat": 10.0953, "lng": 105.7861},

    # --- 19. KIÊN GIANG (4) ---
    ("Kiên Giang", "Thành phố Phú Quốc"): {"lat": 10.2188, "lng": 103.9630},
    ("Kiên Giang", "Thành phố Hà Tiên"): {"lat": 10.3831, "lng": 104.4878},
    ("Kiên Giang", "Huyện Kiên Lương"): {"lat": 10.2528, "lng": 104.6022},
    ("Kiên Giang", "Thành phố Rạch Giá"): {"lat": 10.0125, "lng": 105.0809},

    # --- 20. THANH HÓA (2) ---
    ("Thanh Hóa", "Thành phố Thanh Hóa"): {"lat": 19.8067, "lng": 105.7852},
    ("Thanh Hóa", "Huyện Triệu Sơn"): {"lat": 19.8053, "lng": 105.5950},

    # --- 21. QUẢNG NINH (4) ---
    ("Quảng Ninh", "Thành phố Hạ Long"): {"lat": 20.9599, "lng": 107.0425},
    ("Quảng Ninh", "Thành phố Cẩm Phả"): {"lat": 21.0108, "lng": 107.2756},
    ("Quảng Ninh", "Huyện Vân Đồn"): {"lat": 21.0522, "lng": 107.4314},
    ("Quảng Ninh", "Thị xã Đông Triều"): {"lat": 21.0836, "lng": 106.5122},

    # --- 22. ĐỒNG THÁP (3) ---
    ("Đồng Tháp", "Thành phố Cao Lãnh"): {"lat": 10.4602, "lng": 105.6329},
    ("Đồng Tháp", "Huyện Châu Thành"): {"lat": 10.2500, "lng": 105.8400},
    ("Đồng Tháp", "Thành phố Sa Đéc"): {"lat": 10.2925, "lng": 105.7564},

    # --- 23. BẾN TRE (1) ---
    ("Bến Tre", "Thành phố Bến Tre"): {"lat": 10.2434, "lng": 106.3756},

    # --- 24. PHÚ YÊN (3) ---
    ("Phú Yên", "Thị xã Sông Cầu"): {"lat": 13.4556, "lng": 109.2225},
    ("Phú Yên", "Thành phố Tuy Hòa"): {"lat": 13.0955, "lng": 109.3209},
    ("Phú Yên", "Huyện Tuy An"): {"lat": 13.2856, "lng": 109.2119},

    # --- 25. HẬU GIANG (2) ---
    ("Hậu Giang", "Huyện Châu Thành"): {"lat": 9.9306, "lng": 105.8028},
    ("Hậu Giang", "Huyện Châu Thành A"): {"lat": 9.9317, "lng": 105.6500},

    # --- 26. QUẢNG NGÃI (3) ---
    ("Quảng Ngãi", "Thành phố Quảng Ngãi"): {"lat": 15.1214, "lng": 108.8044},
    ("Quảng Ngãi", "Huyện Tư Nghĩa"): {"lat": 15.0833, "lng": 108.8333},
    ("Quảng Ngãi", "Thị xã Đức Phổ"): {"lat": 14.8128, "lng": 108.9583},

    # --- 27. THỪA THIÊN HUẾ (2) ---
    ("Thừa Thiên Huế", "Thành phố Huế"): {"lat": 16.4637, "lng": 107.5909},
    ("Thừa Thiên Huế", "Thị xã Hương Thủy"): {"lat": 16.4017, "lng": 107.6889},

    # --- 28. TRÀ VINH (2) ---
    ("Trà Vinh", "Thành phố Trà Vinh"): {"lat": 9.9347, "lng": 106.3453},
    ("Trà Vinh", "Huyện Càng Long"): {"lat": 9.9922, "lng": 106.2044},

    # --- 29. NGHỆ AN (2) ---
    ("Nghệ An", "Thành phố Vinh"): {"lat": 18.6796, "lng": 105.6813},
    ("Nghệ An", "Huyện Nghi Lộc"): {"lat": 18.7867, "lng": 105.6811},

    # --- 30. QUẢNG TRỊ (1) ---
    ("Quảng Trị", "Thành phố Đông Hà"): {"lat": 16.8163, "lng": 107.1003},

    # --- 31. THÁI NGUYÊN (1) ---
    ("Thái Nguyên", "Thành phố Thái Nguyên"): {"lat": 21.5672, "lng": 105.8252},

    # --- 32. AN GIANG (1) ---
    ("An Giang", "Thành phố Long Xuyên"): {"lat": 10.3864, "lng": 105.4352},

    # --- 33. HẢI DƯƠNG (1) ---
    ("Hải Dương", "Thành phố Hải Dương"): {"lat": 20.9373, "lng": 106.3146},

    # --- 34. SÓC TRĂNG (1) ---
    ("Sóc Trăng", "Thành phố Sóc Trăng"): {"lat": 9.6025, "lng": 105.9739},

    # --- 35. HÀ NAM (2) ---
    ("Hà Nam", "Thành phố Phủ Lý"): {"lat": 20.5411, "lng": 105.9229},
    ("Hà Nam", "Thị xã Duy Tiên"): {"lat": 20.6258, "lng": 105.9597},

    # --- 36. BÌNH PHƯỚC (1) ---
    ("Bình Phước", "Huyện Chơn Thành"): {"lat": 11.4184, "lng": 106.6213},

    # --- 37. THÁI BÌNH (1) ---
    ("Thái Bình", "Thành phố Thái Bình"): {"lat": 20.4463, "lng": 106.3366},

    # --- 38. HÒA BÌNH (1) ---
    ("Hòa Bình", "Thành phố Hòa Bình"): {"lat": 20.8172, "lng": 105.3376},

    # --- 39. NINH THUẬN (1) ---
    ("Ninh Thuận", "Thành phố Phan Rang-Tháp Chàm"): {"lat": 11.5643, "lng": 108.9886},

    # --- 40. BẮC NINH (1) ---
    ("Bắc Ninh", "Thành phố Bắc Ninh"): {"lat": 21.1861, "lng": 106.0763},

    # --- 41. BẠC LIÊU (1) ---
    ("Bạc Liêu", "Huyện Đông Hải"): {"lat": 9.1056, "lng": 105.4533},

    # --- 42. ĐẮK NÔNG (1) ---
    ("Đắk Nông", "Huyện Đắk Mil"): {"lat": 12.4533, "lng": 107.6246},

    # --- 43. LÀO CAI (1) ---
    ("Lào Cai", "Huyện Bắc Hà"): {"lat": 22.5389, "lng": 104.2877},

    # --- 44. NINH BÌNH (1) ---
    ("Ninh Bình", "Huyện Kim Sơn"): {"lat": 20.0886, "lng": 106.0853},

    # --- 45. GIA LAI (1) ---
    ("Gia Lai", "Thành phố Pleiku"): {"lat": 13.9833, "lng": 108.0000},

    # --- 46. HƯNG YÊN (1) ---
    ("Hưng Yên", "Huyện Văn Giang"): {"lat": 20.9469, "lng": 105.9369},
}

# Phân cấp 5 ngưỡng giá (VNĐ)
PRICE_TIERS = [
    {"id": "low", "label": "Dưới 5 Tỷ", "max": 5_000_000_000, "color": "#10B981", "badge": "Thấp"},
    {"id": "mid_low", "label": "5 – 10 Tỷ", "max": 10_000_000_000, "color": "#3B82F6", "badge": "Trung bình"},
    {"id": "mid_high", "label": "10 – 18 Tỷ", "max": 18_000_000_000, "color": "#F59E0B", "badge": "Khá cao"},
    {"id": "high", "label": "18 – 30 Tỷ", "max": 30_000_000_000, "color": "#EA580C", "badge": "Cao"},
    {"id": "very_high", "label": "Trên 30 Tỷ", "max": float("inf"), "color": "#EF4444", "badge": "Rất cao"},
]


def _strip_accents(text: str) -> str:
    s = unicodedata.normalize("NFD", str(text or ""))
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.replace("đ", "d").replace("Đ", "D").strip().lower()


# Pre-computed accent-insensitive lookup indexes for instant exact matching
_PROVINCE_CENTER_INDEX: dict[str, dict[str, Any]] = {
    _strip_accents(k): v for k, v in PROVINCE_CENTERS.items()
}
_DISTRICT_COORD_INDEX: dict[tuple[str, str], dict[str, float]] = {
    (_strip_accents(p), _strip_accents(d)): v for (p, d), v in OFFICIAL_DISTRICT_COORDS.items()
}


def _fmt_price(price: float | None) -> str:
    if price is None or not np.isfinite(price) or price <= 0:
        return "N/A"
    if price >= 1_000_000_000:
        return f"{price / 1_000_000_000:.2f} Tỷ"
    return f"{price / 1_000_000:.0f} Triệu"


def _fmt_ppm(ppm: float | None) -> str:
    if ppm is None or not np.isfinite(ppm) or ppm <= 0:
        return "N/A"
    return f"{ppm / 1_000_000:.1f} Tr/m²"


def _safe_float(val: Any, digits: int = 0) -> float:
    try:
        f = float(val)
        if not np.isfinite(f):
            return 0.0
        return round(f, digits)
    except Exception:
        return 0.0


def load_geocode_cache() -> dict:
    if GEOCODE_CACHE_PATH.exists():
        try:
            return json.loads(GEOCODE_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_geocode_cache(cache: dict) -> None:
    GEOCODE_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp_path = GEOCODE_CACHE_PATH.with_suffix(".tmp")
    temp_path.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    temp_path.replace(GEOCODE_CACHE_PATH)


def get_province_center(province: str) -> dict[str, Any] | None:
    """Trả về tọa độ trung tâm hành chính chính thức của Tỉnh/TP (None nếu không có)."""
    if not province:
        return None
    canon_p = normalize_city(province)
    if canon_p in PROVINCE_CENTERS:
        return PROVINCE_CENTERS[canon_p]
    return _PROVINCE_CENTER_INDEX.get(_strip_accents(canon_p or province))


def get_district_centroid(province: str, district: str) -> dict[str, float] | None:
    """
    Tìm tọa độ trung tâm hành chính chính thức của Quận/Huyện.
    Hỗ trợ khớp bỏ dấu tiếng Việt trong cùng tỉnh để tránh lệch chuẩn hóa (vd: Hòang Mai vs Hoàng Mai, Qui Nhơn vs Quy Nhơn).
    """
    canon_p = normalize_city(province) if province else ""
    canon_d = normalize_district(district, canon_p) if district else ""

    if (canon_p, canon_d) in OFFICIAL_DISTRICT_COORDS:
        return OFFICIAL_DISTRICT_COORDS[(canon_p, canon_d)]

    p_key = _strip_accents(canon_p or province)
    d_key = _strip_accents(canon_d or district)
    if (p_key, d_key) in _DISTRICT_COORD_INDEX:
        return _DISTRICT_COORD_INDEX[(p_key, d_key)]

    # Normalize common administrative prefix alias (Qui <-> Quy)
    if "qui nhon" in d_key:
        alt = d_key.replace("qui nhon", "quy nhon")
        if (p_key, alt) in _DISTRICT_COORD_INDEX:
            return _DISTRICT_COORD_INDEX[(p_key, alt)]
    elif "quy nhon" in d_key:
        alt = d_key.replace("quy nhon", "qui nhon")
        if (p_key, alt) in _DISTRICT_COORD_INDEX:
            return _DISTRICT_COORD_INDEX[(p_key, alt)]

    return None


def classify_price_tier(price: float) -> dict:
    for tier in PRICE_TIERS:
        if price <= tier["max"]:
            return tier
    return PRICE_TIERS[-1]


def _predict_batch_with_active_model(rows: list[dict[str, Any]]) -> tuple[np.ndarray | None, dict[str, Any]]:
    """
    Thực hiện dự đoán AI HÀNG LOẠT (vectorized batch) bằng ĐÚNG mô hình đang hoạt động.
    KHÔNG fallback sang mô hình khác, KHÔNG bịa giá, KHÔNG nhân hệ số cứng.
    """
    entry = get_active_model_entry()
    model_info: dict[str, Any] = {
        "ai_available": False,
        "ai_error": "",
        "model_id": (entry or {}).get("model_id"),
        "algorithm": (entry or {}).get("algorithm"),
        "algorithm_display": (entry or {}).get("algorithm_display") or get_algorithm_display((entry or {}).get("algorithm", "")),
        "trained_at": (entry or {}).get("trained_at"),
        "sklearn_version": (entry or {}).get("sklearn_version"),
    }

    if not rows:
        return None, model_info

    try:
        from backend.predict import load_model, FEATURE_COLUMNS as V2_FEATS
        from backend.train_model import add_engineered_features, FEATURE_COLUMNS as V3_FEATS

        bundle = load_model()
        mv = bundle.get("model_version", 1)
        model_info.update({
            "model_id": bundle.get("model_id") or model_info["model_id"],
            "algorithm": bundle.get("algorithm") or model_info["algorithm"],
            "algorithm_display": bundle.get("algorithm_display") or model_info["algorithm_display"],
            "trained_at": bundle.get("trained_at") or model_info["trained_at"],
            "sklearn_version": bundle.get("sklearn_version") or sklearn.__version__,
            "model_version": mv,
        })

        df_in = pd.DataFrame(rows)
        if mv == 3:
            X = add_engineered_features(df_in)[bundle.get("feats") or V3_FEATS]
            log_preds = np.asarray(bundle["model"].predict(X), dtype=float)
            target_tf = bundle.get("target_transform", "log1p")
            smearing = float(bundle.get("smearing_factor", 1.0))
            if target_tf == "log1p":
                preds = np.expm1(np.clip(log_preds, 10.0, 29.0)) * smearing
            else:
                preds = np.exp(np.clip(log_preds, 10.0, 29.0)) * smearing
        elif mv == 2:
            df_in["district_ward"] = (
                df_in["district"].fillna("").astype(str) + "::" + df_in["ward"].fillna("").astype(str)
            )
            df_in["log_area"] = np.log(np.maximum(pd.to_numeric(df_in["area"], errors="coerce").fillna(1.0), 1.0))
            X = df_in[V2_FEATS]
            log_preds = np.asarray(bundle["model"].predict(X), dtype=float)
            preds = np.exp(np.clip(log_preds, 10.0, 29.0))
        else:
            slope = float(bundle["slope"])
            intercept = float(bundle["intercept"])
            areas = np.maximum(pd.to_numeric(df_in["area"], errors="coerce").fillna(1.0).to_numpy(dtype=float), 1.0)
            log_ppm_base = intercept + slope * np.log(areas)
            X = pd.DataFrame({
                "location": df_in["location"].fillna("").astype(str),
                "ward": df_in["ward"].fillna("").astype(str),
                "rooms": pd.to_numeric(df_in["rooms"], errors="coerce").fillna(0.0),
                "toilets": pd.to_numeric(df_in["toilets"], errors="coerce").fillna(0.0),
            })
            log_ppm_q = np.asarray(bundle["model"].predict(X), dtype=float)
            preds = np.exp(log_ppm_base + log_ppm_q) * areas

        preds = np.maximum(np.nan_to_num(preds, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
        model_info["ai_available"] = True
        return preds, model_info
    except Exception as exc:
        model_info["ai_available"] = False
        model_info["ai_error"] = str(exc)
        return None, model_info


def _current_map_signature() -> tuple[Any, ...]:
    ds_sig = _dataset_signature() or (0, 0)
    entry = get_active_model_entry()
    active_id = (entry or {}).get("model_id") or ""
    return (MAP_CACHE_VERSION, ds_sig[0], ds_sig[1], active_id, sklearn.__version__)


def _build_map_ai_cache(force: bool = False) -> dict[str, Any]:
    """
    Đọc database/dataset.csv một lần khi dataset hoặc mô hình active thay đổi:
    - Tổng hợp số liệu THỰC TẾ cho toàn bộ 46 Tỉnh/TP, 180 Quận/Huyện và các Phường/Xã tiêu biểu.
    - Chọn mẫu tin bán THỰC TẾ đại diện từ mọi quận/huyện (mỗi quận tối đa 30 tin, quận <= 30 lấy toàn bộ)
      để phục vụ lọc diện tích / loại hình BĐS / khoảng giá và dự đoán AI theo lô.
    - Chạy MỘT lần batch predict trên mô hình đang hoạt động.
    """
    global _MAP_MEM_CACHE, _MAP_MEM_SIG

    sig = _current_map_signature()
    if not force and MAP_AI_CACHE_PATH.exists():
        try:
            cached = json.loads(MAP_AI_CACHE_PATH.read_text(encoding="utf-8"))
            if (
                cached.get("version") == sig[0]
                and cached.get("source_size") == sig[1]
                and cached.get("source_mtime_ns") == sig[2]
                and cached.get("model_id_sig") == sig[3]
                and cached.get("sklearn_version") == sig[4]
            ):
                _MAP_MEM_CACHE = cached
                _MAP_MEM_SIG = sig
                return cached
        except Exception:
            pass

    if not DATASET_PATH.exists():
        empty = {
            "version": sig[0],
            "source_size": sig[1],
            "source_mtime_ns": sig[2],
            "model_id_sig": sig[3],
            "sklearn_version": sig[4],
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "model_info": {
                "ai_available": False,
                "ai_error": "Không tìm thấy file database/dataset.csv.",
                "model_id": sig[3] or None,
                "algorithm_display": "",
                "trained_at": None,
            },
            "property_types": [],
            "provinces": {},
            "districts": {},
            "samples": [],
        }
        return empty

    use_cols = [
        "title", "property_type_name", "price", "area",
        "location", "ward", "district_name", "district",
        "street_name", "rooms", "toilets", "floor_count",
        "frontage_width", "road_width", "house_direction",
    ]
    header_cols = list(pd.read_csv(DATASET_PATH, nrows=0).columns)
    read_cols = [c for c in use_cols if c in header_cols]
    df = pd.read_csv(DATASET_PATH, usecols=read_cols, low_memory=False)

    if "location" not in df.columns and "province_name" in header_cols:
        df["location"] = pd.read_csv(DATASET_PATH, usecols=["province_name"])["province_name"]
    if "district" not in df.columns:
        df["district"] = df["district_name"] if "district_name" in df.columns else ""
    if "ward" not in df.columns:
        df["ward"] = ""
    if "title" not in df.columns:
        df["title"] = ""
    if "property_type_name" not in df.columns:
        df["property_type_name"] = "Nhà"

    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df["area"] = pd.to_numeric(df["area"], errors="coerce")

    # Chuẩn hóa nhanh bằng unique-value dict mapping (nhất quán với dataset_cache.py)
    city_uniques = df["location"].dropna().astype(str).unique()
    city_map = {v: normalize_city(v) for v in city_uniques}
    df["_city"] = df["location"].astype(str).map(city_map).fillna("")
    df.loc[df["location"].isna(), "_city"] = ""

    raw_dist = df["district"].fillna("").astype(str)
    pair_df = pd.DataFrame({"c": df["_city"], "d": raw_dist}).drop_duplicates()
    pair_map = {(c, d): normalize_district(d, c) for c, d in zip(pair_df["c"], pair_df["d"])}
    df["_district"] = [pair_map.get((c, d), "") for c, d in zip(df["_city"], raw_dist)]

    ward_uniques = df["ward"].dropna().astype(str).unique()
    ward_map = {v: normalize_ward(v) for v in ward_uniques}
    df["_ward"] = df["ward"].astype(str).map(ward_map).fillna("")
    df.loc[df["ward"].isna(), "_ward"] = ""

    df["_pt"] = df["property_type_name"].fillna("Nhà").astype(str).str.strip()
    df.loc[df["_pt"] == "", "_pt"] = "Nhà"

    title_lower = df["title"].fillna("").astype(str).str.lower()
    is_rent = title_lower.str.contains(RENT_PATTERN, regex=True, na=False)
    sale_mask = (
        (df["_city"] != "")
        & (df["_ward"] != "")
        & df["price"].notna()
        & df["area"].notna()
        & (df["price"] >= 100_000_000)
        & (df["price"] <= 500_000_000_000)
        & (df["area"] >= 10)
        & (df["area"] <= 2_000)
        & (~is_rent)
    )
    df_sale = df[sale_mask].copy()
    df_sale["_ppm"] = df_sale["price"] / df_sale["area"]
    df_sale = df_sale[df_sale["_ppm"].between(5_000_000, 3_000_000_000)].copy()

    dedup_cols = [c for c in ["_city", "_district", "_ward", "street_name", "price", "area", "rooms", "toilets", "floor_count"] if c in df_sale.columns]
    if dedup_cols:
        df_sale = df_sale.drop_duplicates(subset=dedup_cols).copy()

    # Numeric optional features
    for src, dst, min_v, max_v in [
        ("rooms", "_rooms", 1.0, 30.0),
        ("toilets", "_toilets", 1.0, 30.0),
        ("floor_count", "_floors", 1.0, 30.0),
        ("frontage_width", "_frontage", 1.0, 50.0),
        ("road_width", "_road", 0.5, 60.0),
    ]:
        if src in df_sale.columns:
            arr = pd.to_numeric(df_sale[src], errors="coerce")
            df_sale[dst] = arr.where((arr >= min_v) & (arr <= max_v), np.nan)
        else:
            df_sale[dst] = np.nan

    if "street_name" in df_sale.columns:
        df_sale["_street"] = df_sale["street_name"].fillna("").astype(str).str.strip().str.lower()
    else:
        df_sale["_street"] = ""

    if "house_direction" in df_sale.columns:
        dir_uniques = df_sale["house_direction"].dropna().astype(str).unique()
        dir_map = {v: normalize_direction(v) for v in dir_uniques}
        df_sale["_dir"] = df_sale["house_direction"].astype(str).map(dir_map).fillna("")
        df_sale.loc[df_sale["house_direction"].isna(), "_dir"] = ""
    else:
        df_sale["_dir"] = ""

    # Property types list (actual values from dataset)
    pt_counts = df_sale["_pt"].value_counts()
    property_types = [str(k) for k in pt_counts.index.tolist()]

    # Build district & province aggregate stats + real sample rows for batch AI prediction
    provinces_data: dict[str, dict[str, Any]] = {}
    districts_data: dict[str, dict[str, Any]] = {}
    sample_records: list[dict[str, Any]] = []
    batch_inputs: list[dict[str, Any]] = []
    batch_meta: list[tuple[str, Any]] = []  # ("sample", sample_idx) | ("district", key) | ("ward", (dkey, w_idx))

    rng = np.random.default_rng(42)

    for city, cg in df_sale.groupby("_city", sort=False):
        city = str(city)
        cp = cg["price"].to_numpy()
        cppm = cg["_ppm"].to_numpy()
        ca = cg["area"].to_numpy()
        c_rooms = cg["_rooms"].dropna()
        c_toilets = cg["_toilets"].dropna()

        provinces_data[city] = {
            "province": city,
            "count": int(len(cp)),
            "avg_price": _safe_float(np.mean(cp), 0),
            "median_price": _safe_float(np.median(cp), 0),
            "min_price": _safe_float(np.min(cp), 0),
            "max_price": _safe_float(np.max(cp), 0),
            "avg_ppm": _safe_float(np.mean(cppm), 0),
            "median_ppm": _safe_float(np.median(cppm), 0),
            "avg_area": _safe_float(np.mean(ca), 1),
            "median_area": _safe_float(np.median(ca), 1),
            "median_rooms": _safe_float(c_rooms.median(), 1) if len(c_rooms) else 0.0,
            "median_toilets": _safe_float(c_toilets.median(), 1) if len(c_toilets) else 0.0,
            "district_count": int(cg[cg["_district"] != ""]["_district"].nunique()),
            "ward_count": int(cg["_ward"].nunique()),
        }

        cg_d = cg[cg["_district"] != ""]
        for dist, dg in cg_d.groupby("_district", sort=False):
            dist = str(dist)
            dkey = f"{city}::{dist}"
            dp = dg["price"].to_numpy()
            dppm = dg["_ppm"].to_numpy()
            da = dg["area"].to_numpy()
            d_rooms = dg["_rooms"].dropna()
            d_toilets = dg["_toilets"].dropna()
            d_floors = dg["_floors"].dropna()
            d_front = dg["_frontage"].dropna()
            d_road = dg["_road"].dropna()

            # Top wards real stats
            ward_rows = []
            for w_name, wg in dg.groupby("_ward", sort=False):
                w_name = str(w_name)
                if not w_name:
                    continue
                wp = wg["price"].to_numpy()
                wppm = wg["_ppm"].to_numpy()
                wa = wg["area"].to_numpy()
                wr = wg["_rooms"].dropna()
                wt = wg["_toilets"].dropna()
                ward_rows.append({
                    "ward": w_name,
                    "count": int(len(wp)),
                    "avg_price": _safe_float(np.mean(wp), 0),
                    "median_price": _safe_float(np.median(wp), 0),
                    "min_price": _safe_float(np.min(wp), 0),
                    "max_price": _safe_float(np.max(wp), 0),
                    "avg_ppm": _safe_float(np.mean(wppm), 0),
                    "avg_area": _safe_float(np.mean(wa), 1),
                    "median_area": _safe_float(np.median(wa), 1),
                    "median_rooms": _safe_float(wr.median(), 1) if len(wr) else 0.0,
                    "median_toilets": _safe_float(wt.median(), 1) if len(wt) else 0.0,
                    "ai_price": 0.0,
                    "ai_ppm": 0.0,
                })
            ward_rows.sort(key=lambda x: x["count"], reverse=True)
            top_wards = ward_rows[:MAX_WARDS_PER_DISTRICT]

            districts_data[dkey] = {
                "province": city,
                "district": dist,
                "count": int(len(dp)),
                "avg_price": _safe_float(np.mean(dp), 0),
                "median_price": _safe_float(np.median(dp), 0),
                "min_price": _safe_float(np.min(dp), 0),
                "max_price": _safe_float(np.max(dp), 0),
                "avg_ppm": _safe_float(np.mean(dppm), 0),
                "median_ppm": _safe_float(np.median(dppm), 0),
                "avg_area": _safe_float(np.mean(da), 1),
                "median_area": _safe_float(np.median(da), 1),
                "median_rooms": _safe_float(d_rooms.median(), 1) if len(d_rooms) else 0.0,
                "median_toilets": _safe_float(d_toilets.median(), 1) if len(d_toilets) else 0.0,
                "median_floors": _safe_float(d_floors.median(), 1) if len(d_floors) else 0.0,
                "ai_typical_price": 0.0,
                "ai_typical_ppm": 0.0,
                "ai_avg_price": 0.0,
                "ai_median_price": 0.0,
                "ai_min_price": 0.0,
                "ai_max_price": 0.0,
                "ai_avg_ppm": 0.0,
                "ai_diff_pct": 0.0,
                "ai_sample_count": 0,
                "top_wards": top_wards,
            }

            # Typical district profile for AI prediction
            med_pt = str(dg["_pt"].mode().iloc[0]) if len(dg) else "Nhà"
            batch_inputs.append({
                "location": city,
                "district": dist,
                "ward": top_wards[0]["ward"] if top_wards else "",
                "property_type": med_pt,
                "street_clean": "",
                "direction": "",
                "area": float(np.median(da)),
                "rooms": float(d_rooms.median()) if len(d_rooms) else float("nan"),
                "toilets": float(d_toilets.median()) if len(d_toilets) else float("nan"),
                "floors": float(d_floors.median()) if len(d_floors) else float("nan"),
                "frontage": float(d_front.median()) if len(d_front) else float("nan"),
                "road_width": float(d_road.median()) if len(d_road) else float("nan"),
            })
            batch_meta.append(("district", dkey))

            # Typical ward profiles (for top wards)
            for w_idx, w_obj in enumerate(top_wards):
                batch_inputs.append({
                    "location": city,
                    "district": dist,
                    "ward": w_obj["ward"],
                    "property_type": med_pt,
                    "street_clean": "",
                    "direction": "",
                    "area": float(w_obj["median_area"] or w_obj["avg_area"] or np.median(da)),
                    "rooms": float(w_obj["median_rooms"]) if w_obj["median_rooms"] > 0 else (float(d_rooms.median()) if len(d_rooms) else float("nan")),
                    "toilets": float(w_obj["median_toilets"]) if w_obj["median_toilets"] > 0 else (float(d_toilets.median()) if len(d_toilets) else float("nan")),
                    "floors": float(d_floors.median()) if len(d_floors) else float("nan"),
                    "frontage": float("nan"),
                    "road_width": float("nan"),
                })
                batch_meta.append(("ward", (dkey, w_idx)))

            # Real sampled listings from this district (for dynamic area/price/property_type filters & real AI eval)
            n_d = len(dg)
            if n_d <= SAMPLE_PER_DISTRICT:
                picked = dg
            else:
                pick_idx = rng.choice(n_d, size=SAMPLE_PER_DISTRICT, replace=False)
                picked = dg.iloc[pick_idx]

            for (
                w_v, pt_v, p_v, a_v, ppm_v,
                r_raw, t_raw, f_raw, fr_raw, rd_raw,
                st_v, dir_v
            ) in zip(
                picked["_ward"].tolist(),
                picked["_pt"].tolist(),
                picked["price"].to_numpy(),
                picked["area"].to_numpy(),
                picked["_ppm"].to_numpy(),
                picked["_rooms"].to_numpy(),
                picked["_toilets"].to_numpy(),
                picked["_floors"].to_numpy(),
                picked["_frontage"].to_numpy(),
                picked["_road"].to_numpy(),
                picked["_street"].tolist(),
                picked["_dir"].tolist(),
            ):
                s_idx = len(sample_records)
                r_val = float(r_raw) if np.isfinite(r_raw) else float("nan")
                t_val = float(t_raw) if np.isfinite(t_raw) else float("nan")
                f_val = float(f_raw) if np.isfinite(f_raw) else float("nan")
                fr_val = float(fr_raw) if np.isfinite(fr_raw) else float("nan")
                rd_val = float(rd_raw) if np.isfinite(rd_raw) else float("nan")

                sample_records.append({
                    "c": city,
                    "d": dist,
                    "w": str(w_v),
                    "pt": str(pt_v),
                    "p": _safe_float(p_v, 0),
                    "a": _safe_float(a_v, 1),
                    "ppm": _safe_float(ppm_v, 0),
                    "r": int(round(r_val)) if np.isfinite(r_val) else 0,
                    "t": int(round(t_val)) if np.isfinite(t_val) else 0,
                    "f": int(round(f_val)) if np.isfinite(f_val) else 0,
                    "ai": 0.0,
                })
                batch_inputs.append({
                    "location": city,
                    "district": dist,
                    "ward": str(w_v),
                    "property_type": str(pt_v),
                    "street_clean": str(st_v),
                    "direction": str(dir_v),
                    "area": float(a_v),
                    "rooms": r_val,
                    "toilets": t_val,
                    "floors": f_val,
                    "frontage": fr_val,
                    "road_width": rd_val,
                })
                batch_meta.append(("sample", s_idx))

    # Execute ONE vectorized batch prediction on the active model
    preds, model_info = _predict_batch_with_active_model(batch_inputs)
    if preds is not None and model_info.get("ai_available"):
        dist_ai_lists: dict[str, list[tuple[float, float, float]]] = {}  # dkey -> [(actual, ai, area)]
        prov_ai_lists: dict[str, list[tuple[float, float, float]]] = {}

        for pred_val, (kind, ref) in zip(preds.tolist(), batch_meta):
            if kind == "sample":
                rec = sample_records[ref]
                rec["ai"] = _safe_float(pred_val, 0)
                if pred_val > 0 and rec["a"] > 0:
                    dkey = f"{rec['c']}::{rec['d']}"
                    dist_ai_lists.setdefault(dkey, []).append((rec["p"], pred_val, rec["a"]))
                    prov_ai_lists.setdefault(rec["c"], []).append((rec["p"], pred_val, rec["a"]))
            elif kind == "district":
                dobj = districts_data[ref]
                dobj["ai_typical_price"] = _safe_float(pred_val, 0)
                med_a = dobj["median_area"] or dobj["avg_area"] or 1.0
                dobj["ai_typical_ppm"] = _safe_float(pred_val / med_a, 0)
            elif kind == "ward":
                dkey, w_idx = ref
                wobj = districts_data[dkey]["top_wards"][w_idx]
                wobj["ai_price"] = _safe_float(pred_val, 0)
                wa = wobj["median_area"] or wobj["avg_area"] or 1.0
                wobj["ai_ppm"] = _safe_float(pred_val / wa, 0)

        for dkey, vals in dist_ai_lists.items():
            dobj = districts_data[dkey]
            ai_arr = np.array([v[1] for v in vals], dtype=float)
            act_arr = np.array([v[0] for v in vals], dtype=float)
            area_arr = np.maximum(np.array([v[2] for v in vals], dtype=float), 1.0)
            dobj["ai_avg_price"] = _safe_float(np.mean(ai_arr), 0)
            dobj["ai_median_price"] = _safe_float(np.median(ai_arr), 0)
            dobj["ai_min_price"] = _safe_float(np.min(ai_arr), 0)
            dobj["ai_max_price"] = _safe_float(np.max(ai_arr), 0)
            dobj["ai_avg_ppm"] = _safe_float(np.mean(ai_arr / area_arr), 0)
            dobj["ai_sample_count"] = len(vals)
            mean_act = float(np.mean(act_arr))
            if mean_act > 0:
                dobj["ai_diff_pct"] = _safe_float((np.mean(ai_arr) - mean_act) / mean_act * 100, 1)

        for prov, vals in prov_ai_lists.items():
            pobj = provinces_data[prov]
            ai_arr = np.array([v[1] for v in vals], dtype=float)
            act_arr = np.array([v[0] for v in vals], dtype=float)
            area_arr = np.maximum(np.array([v[2] for v in vals], dtype=float), 1.0)
            pobj["ai_avg_price"] = _safe_float(np.mean(ai_arr), 0)
            pobj["ai_median_price"] = _safe_float(np.median(ai_arr), 0)
            pobj["ai_min_price"] = _safe_float(np.min(ai_arr), 0)
            pobj["ai_max_price"] = _safe_float(np.max(ai_arr), 0)
            pobj["ai_avg_ppm"] = _safe_float(np.mean(ai_arr / area_arr), 0)
            pobj["ai_sample_count"] = len(vals)
            mean_act = float(np.mean(act_arr))
            if mean_act > 0:
                pobj["ai_diff_pct"] = _safe_float((np.mean(ai_arr) - mean_act) / mean_act * 100, 1)

    payload: dict[str, Any] = {
        "version": sig[0],
        "source_size": sig[1],
        "source_mtime_ns": sig[2],
        "model_id_sig": sig[3],
        "sklearn_version": sig[4],
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "model_info": model_info,
        "property_types": property_types,
        "provinces": provinces_data,
        "districts": districts_data,
        "samples": sample_records,
    }

    # Atomic write
    MAP_AI_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".map_ai_cache.", suffix=".tmp", dir=MAP_AI_CACHE_PATH.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, MAP_AI_CACHE_PATH)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)

    _MAP_MEM_CACHE = payload
    _MAP_MEM_SIG = sig
    return payload


def get_map_ai_cache(force: bool = False) -> dict[str, Any]:
    global _MAP_MEM_CACHE, _MAP_MEM_SIG
    sig = _current_map_signature()
    if not force and _MAP_MEM_CACHE is not None and _MAP_MEM_SIG == sig:
        return _MAP_MEM_CACHE
    with _MAP_CACHE_LOCK:
        if not force and _MAP_MEM_CACHE is not None and _MAP_MEM_SIG == sig:
            return _MAP_MEM_CACHE
        return _build_map_ai_cache(force=force)


def invalidate_map_cache() -> None:
    """Xóa cache bản đồ trong RAM (tự động build lại theo mô hình/dataset mới nhất ở request kế tiếp)."""
    global _MAP_MEM_CACHE, _MAP_MEM_SIG
    _MAP_MEM_CACHE = None
    _MAP_MEM_SIG = None


def _has_extra_filters(min_area: float, max_area: float, property_type: str) -> bool:
    return (min_area > 0) or (max_area > 0) or (bool(property_type) and property_type.lower() != "all")


def _summarize_samples(recs: list[dict[str, Any]], ai_available: bool) -> dict[str, Any]:
    if not recs:
        return {"count": 0}
    prices = np.array([r["p"] for r in recs], dtype=float)
    areas = np.maximum(np.array([r["a"] for r in recs], dtype=float), 1.0)
    ppms = prices / areas
    rooms = [r["r"] for r in recs if r.get("r", 0) > 0]
    toilets = [r["t"] for r in recs if r.get("t", 0) > 0]
    out: dict[str, Any] = {
        "count": len(recs),
        "avg_price": _safe_float(np.mean(prices), 0),
        "median_price": _safe_float(np.median(prices), 0),
        "min_price": _safe_float(np.min(prices), 0),
        "max_price": _safe_float(np.max(prices), 0),
        "avg_ppm": _safe_float(np.mean(ppms), 0),
        "avg_area": _safe_float(np.mean(areas), 1),
        "median_rooms": _safe_float(np.median(rooms), 1) if rooms else 0.0,
        "median_toilets": _safe_float(np.median(toilets), 1) if toilets else 0.0,
    }
    ai_vals = [r["ai"] for r in recs if ai_available and r.get("ai", 0) > 0]
    if ai_vals:
        ai_arr = np.array(ai_vals, dtype=float)
        ai_areas = np.maximum(np.array([r["a"] for r in recs if r.get("ai", 0) > 0], dtype=float), 1.0)
        act_match = np.array([r["p"] for r in recs if r.get("ai", 0) > 0], dtype=float)
        mean_act = float(np.mean(act_match))
        out.update({
            "ai_avg_price": _safe_float(np.mean(ai_arr), 0),
            "ai_median_price": _safe_float(np.median(ai_arr), 0),
            "ai_min_price": _safe_float(np.min(ai_arr), 0),
            "ai_max_price": _safe_float(np.max(ai_arr), 0),
            "ai_avg_ppm": _safe_float(np.mean(ai_arr / ai_areas), 0),
            "ai_sample_count": len(ai_vals),
            "ai_diff_pct": _safe_float((np.mean(ai_arr) - mean_act) / mean_act * 100, 1) if mean_act > 0 else 0.0,
        })
    return out


def _build_region_stats(items: list[dict[str, Any]], ai_available: bool) -> dict[str, Any]:
    tier_counts = {t["id"]: {"id": t["id"], "label": t["label"], "color": t["color"], "count": 0, "listings": 0} for t in PRICE_TIERS}
    total_listings = 0
    ds_price_w = 0.0
    ds_ppm_w = 0.0
    ds_min = float("inf")
    ds_max = 0.0
    ai_price_w = 0.0
    ai_ppm_w = 0.0
    ai_w_total = 0
    ai_min = float("inf")
    ai_max = 0.0

    for it in items:
        cnt = int(it.get("count", 0))
        total_listings += cnt
        ds_p = float(it.get("dataset_price", 0))
        ds_ppm = float(it.get("dataset_price_per_m2", 0))
        ds_price_w += ds_p * cnt
        ds_ppm_w += ds_ppm * cnt
        if it.get("min_price", 0) > 0:
            ds_min = min(ds_min, float(it["min_price"]))
        if it.get("max_price", 0) > 0:
            ds_max = max(ds_max, float(it["max_price"]))

        ai_p = float(it.get("ai_price") or 0)
        ai_ppm = float(it.get("ai_price_per_m2") or 0)
        if ai_available and ai_p > 0 and cnt > 0:
            ai_price_w += ai_p * cnt
            ai_ppm_w += ai_ppm * cnt
            ai_w_total += cnt
            if it.get("ai_min_price", 0) > 0:
                ai_min = min(ai_min, float(it["ai_min_price"]))
            elif ai_p > 0:
                ai_min = min(ai_min, ai_p)
            if it.get("ai_max_price", 0) > 0:
                ai_max = max(ai_max, float(it["ai_max_price"]))
            elif ai_p > 0:
                ai_max = max(ai_max, ai_p)

        tid = it.get("tier_id", "mid_low")
        if tid in tier_counts:
            tier_counts[tid]["count"] += 1
            tier_counts[tid]["listings"] += cnt

    ds_avg = ds_price_w / total_listings if total_listings > 0 else 0.0
    ds_avg_ppm = ds_ppm_w / total_listings if total_listings > 0 else 0.0
    ai_avg = ai_price_w / ai_w_total if ai_w_total > 0 else 0.0
    ai_avg_ppm = ai_ppm_w / ai_w_total if ai_w_total > 0 else 0.0
    ai_diff_pct = ((ai_avg - ds_avg) / ds_avg * 100) if (ai_available and ds_avg > 0 and ai_avg > 0) else 0.0

    comparison = sorted(
        [
            {
                "id": it["id"],
                "title": it["title"],
                "province": it["location"],
                "count": it["count"],
                "dataset_price": it["dataset_price"],
                "dataset_price_formatted": it["dataset_price_formatted"],
                "dataset_ppm_formatted": it["dataset_ppm_formatted"],
                "ai_price": it.get("ai_price") or 0,
                "ai_price_formatted": it.get("ai_price_formatted", "N/A"),
                "ai_diff_pct": it.get("ai_diff_pct", 0.0),
                "color": it["color"],
                "lat": it["lat"],
                "lng": it["lng"],
            }
            for it in items
        ],
        key=lambda x: x["dataset_price"],
        reverse=True,
    )

    return {
        "total_areas": len(items),
        "total_listings": total_listings,
        "dataset_avg_price": _safe_float(ds_avg, 0),
        "dataset_avg_price_formatted": _fmt_price(ds_avg),
        "dataset_min_price": _safe_float(ds_min if ds_min < float("inf") else 0, 0),
        "dataset_min_formatted": _fmt_price(ds_min if ds_min < float("inf") else 0),
        "dataset_max_price": _safe_float(ds_max, 0),
        "dataset_max_formatted": _fmt_price(ds_max),
        "dataset_avg_ppm": _safe_float(ds_avg_ppm, 0),
        "dataset_avg_ppm_formatted": _fmt_ppm(ds_avg_ppm),
        "ai_available": ai_available,
        "ai_avg_price": _safe_float(ai_avg, 0),
        "ai_avg_price_formatted": _fmt_price(ai_avg) if ai_available and ai_avg > 0 else "N/A",
        "ai_min_price": _safe_float(ai_min if ai_min < float("inf") else 0, 0),
        "ai_min_formatted": _fmt_price(ai_min if ai_min < float("inf") else 0) if ai_available and ai_min < float("inf") else "N/A",
        "ai_max_price": _safe_float(ai_max, 0),
        "ai_max_formatted": _fmt_price(ai_max) if ai_available and ai_max > 0 else "N/A",
        "ai_avg_ppm": _safe_float(ai_avg_ppm, 0),
        "ai_avg_ppm_formatted": _fmt_ppm(ai_avg_ppm) if ai_available and ai_avg_ppm > 0 else "N/A",
        "ai_diff_pct": _safe_float(ai_diff_pct, 1),
        "tiers": list(tier_counts.values()),
        "comparison": comparison[:25],
    }


def get_property_map_data(
    province: str = "all",
    district: str = "",
    ward: str = "",
    min_price: float = 0,
    max_price: float = 0,
    min_area: float = 0,
    max_area: float = 0,
    property_type: str = "",
    price_source: str = "dataset",
    limit: int = 500,
) -> dict[str, Any]:
    """
    Trả về dữ liệu bản đồ bất động sản TOÀN QUỐC hoặc theo Tỉnh/Quận/Phường.
    - province = "all" hoặc "" -> Hiển thị ĐẦY ĐỦ 46 tỉnh/thành phố trên bản đồ Việt Nam.
    - province = <tên tỉnh>    -> Hiển thị toàn bộ quận/huyện của tỉnh đó (180/180 có tọa độ chính thức).
    - district / ward          -> Lọc sâu xuống quận/phường cụ thể.
    - Phân biệt rõ Dataset price vs AI predicted price (từ mô hình active mới nhất).
    """
    cache = get_map_ai_cache()
    model_info = dict(cache.get("model_info") or {})
    ai_available = bool(model_info.get("ai_available"))
    property_types = list(cache.get("property_types") or [])

    price_source = (price_source or "dataset").strip().lower()
    if price_source not in ("dataset", "ai", "both"):
        price_source = "dataset"

    raw_prov = (province or "").strip()
    is_nationwide = raw_prov.lower() in ("", "all", "toan quoc", "toàn quốc")
    canon_p = "" if is_nationwide else (normalize_city(raw_prov) or raw_prov)
    canon_d = normalize_district(district, canon_p) if (not is_nationwide and district) else ""
    canon_w = normalize_ward(ward) if ward else ""

    extra_filter = _has_extra_filters(min_area, max_area, property_type)
    pt_filter = (property_type or "").strip().lower()
    if pt_filter == "all":
        pt_filter = ""

    # Pre-filter real sample rows if area or property_type filter is active
    sample_by_key: dict[str, list[dict[str, Any]]] = {}
    if extra_filter or canon_w:
        for r in cache.get("samples", []):
            if not is_nationwide and r["c"].lower() != canon_p.lower():
                continue
            if canon_d and r["d"].lower() != canon_d.lower():
                continue
            if canon_w and r["w"].lower() != canon_w.lower():
                continue
            if min_area > 0 and r["a"] < min_area:
                continue
            if max_area > 0 and r["a"] > max_area:
                continue
            if pt_filter and r["pt"].lower() != pt_filter:
                continue
            key = r["c"] if is_nationwide else f"{r['c']}::{r['d']}"
            sample_by_key.setdefault(key, []).append(r)

    items: list[dict[str, Any]] = []
    heatmap_points: list[dict[str, Any]] = []

    if is_nationwide:
        # -------- CHẾ ĐỘ TOÀN QUỐC: ĐẦY ĐỦ 46/46 TỈNH/THÀNH PHỐ --------
        view_level = "province"
        data_source = "nationwide_province_aggregate"
        center_info = dict(NATIONWIDE_CENTER)

        for p_name, pobj in sorted(cache.get("provinces", {}).items(), key=lambda kv: kv[1]["count"], reverse=True):
            coords = get_province_center(p_name)
            if not coords:
                continue

            if extra_filter:
                recs = sample_by_key.get(p_name, [])
                if not recs:
                    continue
                s = _summarize_samples(recs, ai_available)
                cnt = s["count"]
                ds_price = s["avg_price"]
                ds_med = s["median_price"]
                ds_min = s["min_price"]
                ds_max = s["max_price"]
                ds_ppm = s["avg_ppm"]
                avg_area = s["avg_area"]
                med_rooms = s["median_rooms"]
                med_toilets = s["median_toilets"]
                ai_price = s.get("ai_avg_price", 0.0)
                ai_med = s.get("ai_median_price", 0.0)
                ai_min = s.get("ai_min_price", 0.0)
                ai_max = s.get("ai_max_price", 0.0)
                ai_ppm = s.get("ai_avg_ppm", 0.0)
                ai_diff = s.get("ai_diff_pct", 0.0)
                ai_n = s.get("ai_sample_count", 0)
                is_sample_filtered = True
            else:
                cnt = int(pobj["count"])
                ds_price = float(pobj["avg_price"])
                ds_med = float(pobj["median_price"])
                ds_min = float(pobj["min_price"])
                ds_max = float(pobj["max_price"])
                ds_ppm = float(pobj["avg_ppm"])
                avg_area = float(pobj["avg_area"])
                med_rooms = float(pobj.get("median_rooms") or 0.0)
                med_toilets = float(pobj.get("median_toilets") or 0.0)
                ai_price = float(pobj.get("ai_avg_price") or 0.0)
                ai_med = float(pobj.get("ai_median_price") or 0.0)
                ai_min = float(pobj.get("ai_min_price") or 0.0)
                ai_max = float(pobj.get("ai_max_price") or 0.0)
                ai_ppm = float(pobj.get("ai_avg_ppm") or 0.0)
                ai_diff = float(pobj.get("ai_diff_pct") or 0.0)
                ai_n = int(pobj.get("ai_sample_count") or 0)
                is_sample_filtered = False

            display_price = ai_price if (price_source == "ai" and ai_available and ai_price > 0) else ds_price
            display_ppm = ai_ppm if (price_source == "ai" and ai_available and ai_ppm > 0) else ds_ppm

            if min_price > 0 and display_price < min_price:
                continue
            if max_price > 0 and display_price > max_price:
                continue

            tier = classify_price_tier(display_price)
            # Top districts in this province
            p_dists = [
                dobj for dobj in cache.get("districts", {}).values()
                if dobj["province"] == p_name
            ]
            p_dists.sort(key=lambda x: x["count"], reverse=True)
            top_children = [
                {
                    "name": d["district"],
                    "count": int(d["count"]),
                    "avg_price_formatted": _fmt_price(d["avg_price"]),
                    "avg_ppm_formatted": _fmt_ppm(d["avg_ppm"]),
                    "ai_price_formatted": _fmt_price(d.get("ai_typical_price") or d.get("ai_avg_price")) if ai_available else "N/A",
                }
                for d in p_dists[:6]
            ]

            items.append({
                "id": p_name,
                "title": p_name,
                "level": "province",
                "location": p_name,
                "district": "",
                "ward": "",
                "district_count": int(pobj.get("district_count", 0)),
                "ward_count": int(pobj.get("ward_count", 0)),
                "count": cnt,
                "is_sample_filtered": is_sample_filtered,
                "price": display_price,
                "price_formatted": _fmt_price(display_price),
                "price_per_m2": display_ppm,
                "price_per_m2_formatted": _fmt_ppm(display_ppm),
                "dataset_price": ds_price,
                "dataset_price_formatted": _fmt_price(ds_price),
                "dataset_ppm_formatted": _fmt_ppm(ds_ppm),
                "dataset_price_per_m2": ds_ppm,
                "median_price": ds_med,
                "median_formatted": _fmt_price(ds_med),
                "min_price": ds_min,
                "min_formatted": _fmt_price(ds_min),
                "max_price": ds_max,
                "max_formatted": _fmt_price(ds_max),
                "ai_available": ai_available,
                "ai_price": ai_price,
                "ai_price_formatted": _fmt_price(ai_price) if (ai_available and ai_price > 0) else "N/A",
                "ai_median_formatted": _fmt_price(ai_med) if (ai_available and ai_med > 0) else "N/A",
                "ai_min_price": ai_min,
                "ai_max_price": ai_max,
                "ai_price_per_m2": ai_ppm,
                "ai_ppm_formatted": _fmt_ppm(ai_ppm) if (ai_available and ai_ppm > 0) else "N/A",
                "ai_diff_pct": ai_diff,
                "ai_sample_count": ai_n,
                "area": avg_area,
                "median_rooms": med_rooms,
                "median_toilets": med_toilets,
                "lat": round(float(coords["lat"]), 6),
                "lng": round(float(coords["lng"]), 6),
                "is_exact": False,
                "coord_source": "Tọa độ trung tâm tỉnh/thành phố (ước lượng khu vực)",
                "tier_id": tier["id"],
                "tier_label": tier["label"],
                "color": tier["color"],
                "insufficient_data": cnt < 10,
                "top_children": top_children,
                "top_wards": [],
            })

            weight = float(np.clip(display_ppm / 250_000_000, 0.2, 1.0))
            heatmap_points.append({
                "lat": round(float(coords["lat"]), 6),
                "lng": round(float(coords["lng"]), 6),
                "weight": round(weight, 3),
            })

    else:
        # -------- CHẾ ĐỘ TỈNH / QUẬN / PHƯỜNG --------
        view_level = "ward" if canon_w else "district"
        data_source = "ward_aggregate" if canon_w else "district_aggregate"
        center_info = dict(get_province_center(canon_p) or NATIONWIDE_CENTER)

        for dkey, dobj in sorted(cache.get("districts", {}).items(), key=lambda kv: kv[1]["count"], reverse=True):
            if dobj["province"].lower() != canon_p.lower():
                continue
            d_name = dobj["district"]
            if canon_d and d_name.lower() != canon_d.lower():
                continue

            # Resolve exact district coord; if missing in future dataset updates, fall back to province center (explicitly labeled!)
            coords = get_district_centroid(canon_p, d_name)
            if coords:
                coord_source = "Tọa độ trung tâm quận/huyện (ước lượng khu vực)"
            else:
                p_center = get_province_center(canon_p)
                if not p_center:
                    continue
                coords = {"lat": p_center["lat"], "lng": p_center["lng"]}
                coord_source = "Tọa độ trung tâm tỉnh/TP (ước lượng khu vực)"

            if extra_filter or canon_w:
                recs = sample_by_key.get(dkey, [])
                if not recs:
                    # Also check exact ward aggregate stats if no sample matched the ward
                    if canon_w and not extra_filter:
                        matched_w = next(
                            (w for w in dobj.get("top_wards", []) if w["ward"].lower() == canon_w.lower()),
                            None,
                        )
                        if not matched_w:
                            continue
                        cnt = int(matched_w["count"])
                        ds_price = float(matched_w["avg_price"])
                        ds_med = float(matched_w["median_price"])
                        ds_min = float(matched_w["min_price"])
                        ds_max = float(matched_w["max_price"])
                        ds_ppm = float(matched_w["avg_ppm"])
                        avg_area = float(matched_w["avg_area"])
                        med_rooms = float(matched_w.get("median_rooms") or 0.0)
                        med_toilets = float(matched_w.get("median_toilets") or 0.0)
                        ai_price = float(matched_w.get("ai_price") or 0.0)
                        ai_med = ai_price
                        ai_min = ai_price
                        ai_max = ai_price
                        ai_ppm = float(matched_w.get("ai_ppm") or 0.0)
                        ai_diff = _safe_float((ai_price - ds_price) / ds_price * 100, 1) if (ds_price > 0 and ai_price > 0) else 0.0
                        ai_n = 1 if ai_price > 0 else 0
                        is_sample_filtered = False
                    else:
                        continue
                else:
                    s = _summarize_samples(recs, ai_available)
                    cnt = s["count"]
                    ds_price = s["avg_price"]
                    ds_med = s["median_price"]
                    ds_min = s["min_price"]
                    ds_max = s["max_price"]
                    ds_ppm = s["avg_ppm"]
                    avg_area = s["avg_area"]
                    med_rooms = s["median_rooms"]
                    med_toilets = s["median_toilets"]
                    ai_price = s.get("ai_avg_price", 0.0)
                    ai_med = s.get("ai_median_price", 0.0)
                    ai_min = s.get("ai_min_price", 0.0)
                    ai_max = s.get("ai_max_price", 0.0)
                    ai_ppm = s.get("ai_avg_ppm", 0.0)
                    ai_diff = s.get("ai_diff_pct", 0.0)
                    ai_n = s.get("ai_sample_count", 0)
                    is_sample_filtered = True
            else:
                cnt = int(dobj["count"])
                ds_price = float(dobj["avg_price"])
                ds_med = float(dobj["median_price"])
                ds_min = float(dobj["min_price"])
                ds_max = float(dobj["max_price"])
                ds_ppm = float(dobj["avg_ppm"])
                avg_area = float(dobj["avg_area"])
                med_rooms = float(dobj.get("median_rooms") or 0.0)
                med_toilets = float(dobj.get("median_toilets") or 0.0)
                ai_price = float(dobj.get("ai_avg_price") or dobj.get("ai_typical_price") or 0.0)
                ai_med = float(dobj.get("ai_median_price") or dobj.get("ai_typical_price") or 0.0)
                ai_min = float(dobj.get("ai_min_price") or 0.0)
                ai_max = float(dobj.get("ai_max_price") or 0.0)
                ai_ppm = float(dobj.get("ai_avg_ppm") or dobj.get("ai_typical_ppm") or 0.0)
                ai_diff = float(dobj.get("ai_diff_pct") or 0.0)
                ai_n = int(dobj.get("ai_sample_count") or 0)
                is_sample_filtered = False

            display_price = ai_price if (price_source == "ai" and ai_available and ai_price > 0) else ds_price
            display_ppm = ai_ppm if (price_source == "ai" and ai_available and ai_ppm > 0) else ds_ppm

            if min_price > 0 and display_price < min_price:
                continue
            if max_price > 0 and display_price > max_price:
                continue

            tier = classify_price_tier(display_price)
            top_wards = []
            for w in (dobj.get("top_wards") or [])[:10]:
                if canon_w and w["ward"].lower() != canon_w.lower():
                    continue
                top_wards.append({
                    "ward": w["ward"],
                    "count": int(w["count"]),
                    "avg_price": float(w["avg_price"]),
                    "avg_price_formatted": _fmt_price(float(w["avg_price"])),
                    "avg_ppm_formatted": _fmt_ppm(float(w["avg_ppm"])),
                    "min_price_formatted": _fmt_price(float(w["min_price"])),
                    "max_price_formatted": _fmt_price(float(w["max_price"])),
                    "ai_price_formatted": _fmt_price(float(w.get("ai_price") or 0)) if (ai_available and w.get("ai_price")) else "N/A",
                })

            title = f"{canon_w}, {d_name}" if canon_w else d_name
            items.append({
                "id": d_name,
                "title": title,
                "level": view_level,
                "location": canon_p,
                "district": d_name,
                "ward": canon_w,
                "count": cnt,
                "is_sample_filtered": is_sample_filtered,
                "price": display_price,
                "price_formatted": _fmt_price(display_price),
                "price_per_m2": display_ppm,
                "price_per_m2_formatted": _fmt_ppm(display_ppm),
                "dataset_price": ds_price,
                "dataset_price_formatted": _fmt_price(ds_price),
                "dataset_ppm_formatted": _fmt_ppm(ds_ppm),
                "dataset_price_per_m2": ds_ppm,
                "median_price": ds_med,
                "median_formatted": _fmt_price(ds_med),
                "min_price": ds_min,
                "min_formatted": _fmt_price(ds_min),
                "max_price": ds_max,
                "max_formatted": _fmt_price(ds_max),
                "ai_available": ai_available,
                "ai_price": ai_price,
                "ai_price_formatted": _fmt_price(ai_price) if (ai_available and ai_price > 0) else "N/A",
                "ai_median_formatted": _fmt_price(ai_med) if (ai_available and ai_med > 0) else "N/A",
                "ai_min_price": ai_min,
                "ai_max_price": ai_max,
                "ai_price_per_m2": ai_ppm,
                "ai_ppm_formatted": _fmt_ppm(ai_ppm) if (ai_available and ai_ppm > 0) else "N/A",
                "ai_diff_pct": ai_diff,
                "ai_sample_count": ai_n,
                "area": avg_area,
                "median_rooms": med_rooms,
                "median_toilets": med_toilets,
                "lat": round(float(coords["lat"]), 6),
                "lng": round(float(coords["lng"]), 6),
                "is_exact": False,
                "coord_source": coord_source,
                "location_label": f"Trung tâm hành chính {d_name}",
                "tier_id": tier["id"],
                "tier_label": tier["label"],
                "color": tier["color"],
                "insufficient_data": cnt < 10,
                "top_children": [],
                "top_wards": top_wards,
            })

            weight = float(np.clip(display_ppm / 300_000_000, 0.15, 1.0))
            heatmap_points.append({
                "lat": round(float(coords["lat"]), 6),
                "lng": round(float(coords["lng"]), 6),
                "weight": round(weight, 3),
            })

        if canon_d and items:
            center_info = {"lat": items[0]["lat"], "lng": items[0]["lng"], "zoom": 13 if not canon_w else 14}
        elif canon_d:
            d_c = get_district_centroid(canon_p, canon_d)
            if d_c:
                center_info = {"lat": d_c["lat"], "lng": d_c["lng"], "zoom": 13}

    if limit and limit > 0 and len(items) > limit:
        items = items[:limit]
        heatmap_points = heatmap_points[:limit]

    stats = _build_region_stats(items, ai_available)
    notice = ""
    if not items:
        scope = ", ".join([x for x in [canon_w, canon_d, "Toàn quốc" if is_nationwide else canon_p] if x])
        notice = f"Không có dữ liệu bất động sản phù hợp với bộ lọc hiện tại tại {scope}."

    return {
        "success": True,
        "total": len(items),
        "total_listings": stats["total_listings"],
        "displayed": len(items),
        "province": "all" if is_nationwide else canon_p,
        "province_label": "Toàn quốc" if is_nationwide else canon_p,
        "district": canon_d,
        "ward": canon_w,
        "price_source": price_source,
        "view_level": view_level,
        "center": center_info,
        "tiers": PRICE_TIERS,
        "items": items,
        "heatmap": heatmap_points,
        "stats": stats,
        "model_info": model_info,
        "available_property_types": property_types,
        "notice": notice,
        "data_source": data_source,
        "has_exact_listing_coords": False,
        "generated_at": cache.get("generated_at"),
    }


def geocode_address_google(address: str, api_key: str = None) -> tuple[float, float, bool] | None:
    """Geocode địa chỉ sang Lat/Lng sử dụng Google Geocoding API (chỉ khi có API Key)."""
    if not address or not address.strip():
        return None

    cache = load_geocode_cache()
    norm_addr = address.strip()
    if norm_addr in cache:
        c = cache[norm_addr]
        return c["lat"], c["lng"], True

    api_key = api_key or os.environ.get("GOOGLE_MAPS_API_KEY", "")
    if not api_key:
        return None

    try:
        url = "https://maps.googleapis.com/maps/api/geocode/json?" + urllib.parse.urlencode({
            "address": norm_addr,
            "key": api_key,
            "language": "vi",
            "region": "vn",
        })
        req = urllib.request.Request(url, headers={"User-Agent": "HousePriceAI/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data.get("status") == "OK" and data.get("results"):
                loc = data["results"][0]["geometry"]["location"]
                lat, lng = float(loc["lat"]), float(loc["lng"])
                cache[norm_addr] = {
                    "lat": lat,
                    "lng": lng,
                    "formatted_address": data["results"][0].get("formatted_address", ""),
                    "status": "OK",
                }
                save_geocode_cache(cache)
                return lat, lng, True
    except Exception as e:
        print(f"[WARN] Geocoding API error: {e}")

    return None
