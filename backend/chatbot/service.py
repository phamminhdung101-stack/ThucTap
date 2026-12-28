"""
RealEstateChatService — Trợ lý AI Tư vấn Bất động sản thông minh (v3).

Nguyên tắc:
- Sử dụng trực tiếp dữ liệu THỰC TẾ từ dataset_cache (tổng hợp từ database/dataset.csv chính thức)
  và mô hình Machine Learning MỚI NHẤT đang kích hoạt (predict_price / model_registry).
- Không dùng mock data, không hardcode số liệu thị trường, không bịa xu hướng tăng/giảm.
- Phân biệt rõ ràng giữa: (1) Giá AI dự đoán từ mô hình ML và (2) Giá thống kê từ Dataset.
- Hỗ trợ hỏi nối tiếp đa lượt (Multi-turn context), nhận diện nhiều địa điểm để so sánh,
  phân tích ngân sách, mặt bằng giá theo tỉnh/quận/phường, phòng ngủ, diện tích, loại hình,
  phân tích đầu tư/vay trả góp và giải thích mô hình.
"""
from __future__ import annotations

import os
import re
import unicodedata
from typing import Any

import numpy as np

from backend.connect_db import get_cursor
from backend.dataset_cache import (
    get_cached_city_stats,
    get_cached_district_stats,
    get_cached_stats,
)
from backend.location_service import (
    ALL_VIETNAMESE_PROVINCES,
    CITY_CANONICAL_MAP,
    DISTRICT_TO_CITY_MAP,
    get_active_location_catalog,
    normalize_city,
    normalize_district,
    normalize_ward,
)
from backend.model_registry import get_active_model_entry, get_algorithm_display
from backend.predict import get_model_location_hierarchy, load_model, predict_price

# Từ viết tắt thông dụng khi người dùng gõ tự nhiên
CITY_SHORT_ALIASES: dict[str, str] = {
    "tphcm": "Tp Hồ Chí Minh",
    "tp hcm": "Tp Hồ Chí Minh",
    "tp.hcm": "Tp Hồ Chí Minh",
    "tp. hcm": "Tp Hồ Chí Minh",
    "hcm": "Tp Hồ Chí Minh",
    "sài gòn": "Tp Hồ Chí Minh",
    "sai gon": "Tp Hồ Chí Minh",
    "sg": "Tp Hồ Chí Minh",
    "hn": "Hà Nội",
    "ha noi": "Hà Nội",
    "đn": "Đà Nẵng",
    "dn": "Đà Nẵng",
    "da nang": "Đà Nẵng",
    "bd": "Bình Dương",
    "binh duong": "Bình Dương",
    "brvt": "Bà Rịa - Vũng Tàu",
    "br-vt": "Bà Rịa - Vũng Tàu",
    "vung tau": "Bà Rịa - Vũng Tàu",
    "dong nai": "Đồng Nai",
    "long an": "Long An",
    "can tho": "Cần Thơ",
    "ct": "Cần Thơ",
    "hai phong": "Hải Phòng",
    "hp": "Hải Phòng",
    "nha trang": "Khánh Hòa",
    "da lat": "Lâm Đồng",
}


class RealEstateChatService:
    @staticmethod
    def _get_llm_config() -> dict[str, str]:
        return {
            "api_key": os.environ.get("OPENAI_API_KEY", "").strip(),
            "model": os.environ.get("OPENAI_MODEL", "gpt-4o-mini").strip(),
            "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip(),
        }

    @staticmethod
    def format_currency_vnd(price: float) -> str:
        if not price or not np.isfinite(price) or price <= 0:
            return "0 VNĐ"
        if price >= 1_000_000_000:
            val = price / 1_000_000_000
            return f"{val:.2f} Tỷ VNĐ" if round(val, 2) % 1 != 0 else f"{int(round(val))} Tỷ VNĐ"
        if price >= 1_000_000:
            val = price / 1_000_000
            return f"{val:.1f} Triệu VNĐ" if round(val, 1) % 1 != 0 else f"{int(round(val))} Triệu VNĐ"
        return f"{int(price):,} VNĐ"

    @staticmethod
    def format_ppm(ppm: float) -> str:
        if not ppm or not np.isfinite(ppm) or ppm <= 0:
            return "—"
        if ppm >= 1_000_000_000:
            return f"{ppm / 1_000_000_000:.2f} Tỷ/m²"
        return f"{ppm / 1_000_000:.1f} Tr/m²"

    # ── 1. PHÂN TÍCH NGÔN NGỮ TỰ NHIÊN (NLU & MULTI-ENTITY EXTRACTION) ─────────

    @classmethod
    def _extract_cities(cls, t_norm: str) -> list[str]:
        """Trích xuất TẤT CẢ tỉnh/thành phố xuất hiện trong câu theo thứ tự xuất hiện."""
        found_spans: list[tuple[int, int, str]] = []
        alias_map: dict[str, str] = {}
        alias_map.update({k.lower(): v for k, v in CITY_CANONICAL_MAP.items()})
        alias_map.update({k.lower(): v for k, v in CITY_SHORT_ALIASES.items()})
        for prov in ALL_VIETNAMESE_PROVINCES:
            alias_map[prov.lower()] = prov

        # Bỏ các alias quá dễ trùng tiếng Việt thông thường khi đứng một mình (vd: "đông", "tây", "nam")
        blocked = {"nam", "tây", "đông", "bắc", "tp", "tỉnh"}
        sorted_aliases = sorted(
            (a for a in alias_map.keys() if a not in blocked and len(a) >= 2),
            key=len,
            reverse=True,
        )

        # Avoid matching shorter substring inside an already-matched longer span
        used = [False] * (len(t_norm) + 1)
        for alias in sorted_aliases:
            pattern = r"(?<![a-zà-ỹ0-9])" + re.escape(alias) + r"(?![a-zà-ỹ0-9])"
            for m in re.finditer(pattern, t_norm):
                s, e = m.start(), m.end()
                if any(used[i] for i in range(s, e)):
                    continue
                # Guard 2-char abbreviations (sg, hn, dn, bd, ct, hp) against accidental matches
                if len(alias) <= 2 and re.search(r"^[a-z]+$", alias):
                    if alias in ("hp", "ct", "bd", "dn") and e < len(t_norm) and t_norm[e:e+2] == "m²":
                        continue
                for i in range(s, e):
                    used[i] = True
                found_spans.append((s, e, alias_map[alias]))

        found_spans.sort(key=lambda x: x[0])
        cities: list[str] = []
        for _, _, c in found_spans:
            if c not in cities:
                cities.append(c)
        return cities

    @classmethod
    def _extract_districts(cls, t_norm: str, cities: list[str]) -> list[str]:
        """Trích xuất tất cả quận/huyện theo dữ liệu thực tế và viết tắt (q1..q12, thủ đức...)."""
        found: list[str] = []

        # 1. Explicit Q.1 / Q1 / Quận 12 / Quận Bình Thạnh / Huyện Nhà Bè / TP Thủ Đức
        patterns = [
            r"\bq\.?\s*(\d{1,2})\b",
            r"(quận\s+\d{1,2})\b",
            r"(quận\s+[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+){0,2})",
            r"(huyện\s+[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+){0,2})",
            r"(thị xã\s+[a-zà-ỹ]+(?:\s+[a-zà-ỹ]+){0,2})",
            r"(thành phố\s+thủ\s+đức|thủ\s+đức)",
        ]
        raw_candidates: list[tuple[int, str]] = []
        for pat in patterns:
            for m in re.finditer(pat, t_norm):
                raw = m.group(1) if pat.startswith(r"\bq") else m.group(1)
                if pat.startswith(r"\bq"):
                    val = f"Quận {raw}"
                else:
                    val = re.split(r"(?:,|\s+và\s+|\s+hay\s+|\s+hoặc\s+|\s+so\s+với|\s+phường|\s+xã|\s+giá|\s+diện|\s+tại|\s+tp\b|\s+tphcm)", raw)[0].strip()
                if not val:
                    continue
                norm_d = normalize_district(val, cities[0] if cities else "Tp Hồ Chí Minh")
                if norm_d:
                    raw_candidates.append((m.start(), norm_d))

        # 2. Match real district names known in dataset_cache for extracted cities
        search_cities = cities if cities else list(get_cached_district_stats().keys())
        for c in search_cities[:5]:
            d_stats = get_cached_district_stats(c)
            for d_name in d_stats.keys():
                d_short = re.sub(r"^(quận|huyện|thành phố|thị xã)\s+", "", d_name.lower()).strip()
                if len(d_short) < 3 or d_short.isdigit():
                    continue
                m = re.search(r"(?<![a-zà-ỹ0-9])" + re.escape(d_short) + r"(?![a-zà-ỹ0-9])", t_norm)
                if m:
                    raw_candidates.append((m.start(), d_name))

        raw_candidates.sort(key=lambda x: x[0])
        for _, d in raw_candidates:
            if d not in found:
                found.append(d)
        return found

    @classmethod
    def _extract_wards(cls, t_norm: str) -> list[str]:
        found: list[str] = []
        for m in re.finditer(r"(phường\s+\d+|phường\s+[a-zà-ỹ\s\d]+?|xã\s+[a-zà-ỹ\s\d]+?|thị trấn\s+[a-zà-ỹ\s\d]+?)(?=(?:,|\s+và\s+|\s+hay\s+|\s+quận|\s+huyện|\s+thị xã|\s+tp\b|\s+tphcm|\s+tỉnh|\s+diện tích|\s+giá|\s+có|$))", t_norm):
            w = normalize_ward(m.group(1))
            if w and len(w.split()) <= 4 and w not in found:
                found.append(w)
        return found

    @classmethod
    def extract_property_specs(cls, text: str) -> dict[str, Any]:
        t_norm = unicodedata.normalize("NFC", text).lower().strip()
        specs: dict[str, Any] = {
            "area": None,
            "city": None,
            "cities": [],
            "district": None,
            "districts": [],
            "ward": None,
            "wards": [],
            "street": None,
            "bedrooms": None,
            "bathrooms": None,
            "floors": None,
            "user_price": None,
            "house_type": None,
            "direction": None,
            "frontage": None,
            "road_width": None,
            "legal": None,
            "raw_location": None,
        }

        # 1. Diện tích
        m_area = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:m2|m²|mét vuông|met vuong)", t_norm)
        if m_area:
            specs["area"] = float(m_area.group(1).replace(",", "."))
        else:
            m_area2 = re.search(r"diện tích\s*(?:là|khoảng|tầm|trên|dưới)?\s*(\d+(?:[.,]\d+)?)", t_norm)
            if m_area2:
                specs["area"] = float(m_area2.group(1).replace(",", "."))

        # 2. Giá / Ngân sách
        m_ty = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:tỷ|ty|tỉ|ti\b)", t_norm)
        if m_ty:
            specs["user_price"] = float(m_ty.group(1).replace(",", ".")) * 1_000_000_000
        else:
            m_tr = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:triệu|trieu|tr)\b(?!\s*/?\s*m)", t_norm)
            if m_tr:
                specs["user_price"] = float(m_tr.group(1).replace(",", ".")) * 1_000_000

        # 3. Thông số công trình
        m_bed = re.search(r"(\d+)\s*(?:phòng ngủ|pn|phong ngu)", t_norm)
        if m_bed:
            specs["bedrooms"] = int(m_bed.group(1))
        m_bath = re.search(r"(\d+)\s*(?:phòng vệ sinh|phòng tắm|wc|toilet|pt)", t_norm)
        if m_bath:
            specs["bathrooms"] = int(m_bath.group(1))
        m_floor = re.search(r"(\d+)\s*(?:tầng|lầu)", t_norm)
        if m_floor:
            specs["floors"] = int(m_floor.group(1))

        # 4. Loại nhà, hướng, mặt tiền, đường rộng, pháp lý
        m_ht = re.search(r"\b(nhà mặt phố|nhà phố|biệt thự|nhà liền kề|căn hộ|chung cư|nhà cấp 4|nhà riêng|nhà hẻm|nhà ngõ|đất nền)\b", t_norm)
        if m_ht:
            specs["house_type"] = m_ht.group(1).capitalize()
        m_dir = re.search(r"hướng\s*(đông nam|đông bắc|tây nam|tây bắc|đông|tây|nam|bắc)", t_norm)
        if m_dir:
            specs["direction"] = m_dir.group(1).title()
        m_front = re.search(r"(?:mặt tiền|ngang|bề ngang)\s*(?:rộng)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét|met)\b", t_norm)
        if m_front:
            specs["frontage"] = float(m_front.group(1).replace(",", "."))
        m_rw = re.search(r"(?:đường|hẻm|ngõ)\s*(?:rộng|xe hơi|ô tô)?\s*(\d+(?:[.,]\d+)?)\s*(?:m|mét|met)\b", t_norm)
        if m_rw:
            specs["road_width"] = float(m_rw.group(1).replace(",", "."))
        m_leg = re.search(r"\b(sổ đỏ|sổ hồng|chờ sổ|giấy tờ hợp lệ|hợp đồng mua bán|vi bằng)\b", t_norm)
        if m_leg:
            specs["legal"] = m_leg.group(1).title()

        # 5. Tuyến đường
        m_street = re.search(r"(?:đường|phố)\s+([a-zà-ỹ\s\d]+?)(?=(?:,\s*phường|,\s*quận|\s+phường|\s+quận|\s+diện tích|\s+giá|\s+tại|$))", t_norm)
        if m_street:
            st_raw = m_street.group(1).strip().title()
            if len(st_raw.split()) <= 6:
                specs["street"] = st_raw

        # 6. Địa điểm đa cấp (Cities, Districts, Wards)
        cities = cls._extract_cities(t_norm)
        districts = cls._extract_districts(t_norm, cities)
        wards = cls._extract_wards(t_norm)

        # Suy luận thành phố từ quận/huyện nếu người dùng chỉ nhắc tên quận (VD: "Quận 12", "Cầu Giấy", "Hải Châu")
        if not cities and districts:
            for d in districts:
                d_low = d.lower()
                if d_low in DISTRICT_TO_CITY_MAP:
                    c = DISTRICT_TO_CITY_MAP[d_low]
                    if c not in cities:
                        cities.append(c)
                else:
                    # Tra cứu trong dataset_cache thực tế
                    for c_key, d_map in get_cached_district_stats().items():
                        if any(k.lower() == d_low for k in d_map.keys()):
                            if c_key not in cities:
                                cities.append(c_key)
                            break

        specs["cities"] = cities
        specs["city"] = cities[0] if cities else None
        specs["districts"] = districts
        specs["district"] = districts[0] if districts else None
        specs["wards"] = wards
        specs["ward"] = wards[0] if wards else None

        if not specs["city"]:
            m_loc = re.search(r"(?:ở|tại|khu vực|thành phố|tp\.?)\s+([a-zà-ỹ\d\s]+?)(?=(?:\s+\d+|\s+diện tích|\s+giá|\s+có|\s+bao nhiêu|$|,))", t_norm)
            if m_loc:
                cand = m_loc.group(1).strip()
                if cand and cand not in ("đây", "đó", "nhà", "này", "khu", "mặt phố", "hẻm", "trung tâm", "ngoại thành", "khu vực nào"):
                    specs["raw_location"] = cand.title()

        return specs

    # ── 2. QUẢN LÝ NGỮ CẢNH ĐA LƯỢT (MULTI-TURN CONTEXT) ──────────────────────

    @classmethod
    def _resolve_context_with_history(cls, current_specs: dict, user_message: str, history_messages: list[dict]) -> dict:
        specs = dict(current_specs)
        if not history_messages:
            return specs

        prev_specs = None
        for h in reversed(history_messages):
            # Bỏ qua chính tin nhắn hiện tại vừa lưu vào DB trước khi gọi process_message
            if h.get("role") == "user" and str(h.get("message", "")).strip() == user_message.strip():
                continue
            meta = h.get("metadata")
            if isinstance(meta, dict) and isinstance(meta.get("specs"), dict):
                ps = meta["specs"]
                if ps.get("city") or ps.get("area") or ps.get("user_price") or ps.get("district"):
                    prev_specs = ps
                    break
            if h.get("role") == "user" and h.get("message"):
                p = cls.extract_property_specs(h["message"])
                if p.get("city") or p.get("area") or p.get("user_price") or p.get("district"):
                    prev_specs = p
                    break

        if not prev_specs:
            return specs

        msg_lower = user_message.lower().strip()
        is_explicit_followup = bool(re.search(
            r"\b(còn|thế|nếu|vậy|thì sao|thêm|đổi|tăng|giảm|bớt|ở đó|chỗ đó|khu đó|ngân sách|tầm|khoảng)\b",
            msg_lower,
        ))
        # Short fragment follow-ups like "Khoảng 2 tỷ", "2 tỷ", "80m2", "3 phòng ngủ"
        is_slot_reply = (
            len(user_message.split()) <= 6
            and any(current_specs.get(k) is not None for k in ("user_price", "area", "bedrooms", "bathrooms", "floors", "district", "ward"))
        )

        # Trường hợp đổi thành phố mới -> xóa quận/phường cũ
        if current_specs.get("city") and prev_specs.get("city") and current_specs["city"] != prev_specs["city"]:
            if not specs.get("area") and prev_specs.get("area") and len(current_specs.get("cities", [])) == 1:
                specs["area"] = prev_specs["area"]
            return specs

        # Không có city trong câu mới nhưng là câu nối tiếp hoặc trả lời thông số thiếu (VD: "Khoảng 2 tỷ")
        if not current_specs.get("city") and prev_specs.get("city") and (is_explicit_followup or is_slot_reply):
            specs["city"] = prev_specs["city"]
            specs["cities"] = [prev_specs["city"]]
            if not specs.get("district") and prev_specs.get("district") and not current_specs.get("user_price"):
                specs["district"] = prev_specs["district"]
                specs["districts"] = [prev_specs["district"]]
            if not specs.get("ward") and prev_specs.get("ward") and not current_specs.get("district"):
                specs["ward"] = prev_specs["ward"]
                specs["wards"] = [prev_specs["ward"]]
            if not specs.get("area") and prev_specs.get("area"):
                specs["area"] = prev_specs["area"]
            if not specs.get("bedrooms") and prev_specs.get("bedrooms"):
                specs["bedrooms"] = prev_specs["bedrooms"]

        return specs

    # ── 3. NHẬN DIỆN Ý ĐỊNH (INTENT RECOGNITION) ───────────────────────────────

    @classmethod
    def detect_intents(cls, text: str, specs: dict) -> dict[str, bool]:
        t = text.lower()
        n_cities = len(specs.get("cities") or [])
        n_dists = len(specs.get("districts") or [])
        n_wards = len(specs.get("wards") or [])

        is_compare = bool(
            n_cities >= 2 or n_dists >= 2 or n_wards >= 2
            or re.search(r"\b(so sánh|khác nhau|hơn kém|chênh lệch|cao hơn|thấp hơn|rẻ hơn|đắt hơn|nơi nào rẻ|quận nào rẻ)\b", t)
        )
        is_tradeoff = bool(
            re.search(r"(nhỏ.*trung tâm|lớn.*ngoại thành|nên chọn.*trung tâm|trung tâm hay ngoại thành|ngoại thành hay trung tâm)", t)
        )
        is_buying_tips = bool(
            re.search(r"(lưu ý.*mua nhà|kinh nghiệm mua nhà|cần chuẩn bị.*mua nhà|kiểm tra.*trước khi mua|rủi ro.*mua nhà)", t)
        )
        is_budget = bool(
            (specs.get("user_price") is not None)
            and re.search(r"\b(ngân sách|có\s*\d+|tìm nhà|nên tìm|mua ở đâu|khu vực nào|phù hợp|diện tích bao nhiêu|mua được|dưới\s*\d+)\b", t)
        )
        is_short_budget_reply = (
            specs.get("user_price") is not None
            and not specs.get("area")
            and len(text.split()) <= 5
        )
        has_explicit_predict = bool(
            re.search(r"\b(định giá|dự đoán|ước tính|giá khoảng bao nhiêu|giá.*hợp lý|giá.*đắt|giá.*rẻ|bao tiền)\b", t)
        )
        is_market = bool(
            re.search(r"\b(mặt bằng giá|giá trung bình|thị trường|phân khúc|biến động|xu hướng|thống kê|phổ biến|cao nhất|thấp nhất|theo diện tích|loại hình)\b", t)
            or (specs.get("city") and specs.get("bedrooms") and not specs.get("area"))
            or (specs.get("city") and not specs.get("area") and not specs.get("user_price") and not is_compare and not is_buying_tips and not is_tradeoff and not has_explicit_predict)
        )
        is_invest = bool(
            re.search(r"\b(đầu tư|cho thuê|sinh lời|hoàn vốn|lợi nhuận|yield|trả góp|vay ngân hàng|vay|lãi suất)\b", t)
        )
        is_explain = bool(
            re.search(r"\b(tại sao|giải thích|yếu tố nào|ảnh hưởng nhiều nhất|ảnh hưởng thế nào|nguyên nhân|căn cứ)\b", t)
        )
        is_predict = bool(
            (specs.get("area") and not is_compare and not is_tradeoff)
            or (has_explicit_predict and not is_compare and not is_budget and not is_tradeoff)
        )
        is_search = bool(
            re.search(r"\b(tìm|kiếm|danh sách|có căn nào|có nhà nào)\b", t)
        )

        # If a user mentions both "nhà ở TP.HCM giá 2 tỷ" without area, route to budget instead of missing_area
        if is_short_budget_reply:
            is_budget = True
            is_predict = False

        if is_market and not specs.get("area") and not re.search(r"\b(định giá|dự đoán)\b", t):
            is_predict = False

        if is_compare or is_tradeoff:
            is_predict = False

        return {
            "predict": is_predict,
            "compare": is_compare,
            "market": is_market,
            "budget": is_budget,
            "search": is_search,
            "invest": is_invest,
            "explain": is_explain,
            "tradeoff": is_tradeoff,
            "buying_tips": is_buying_tips,
        }

    # ── 4. CÁC CÔNG CỤ TRUY VẤN DỮ LIỆU THỰC TẾ & ML MODEL ────────────────────

    @classmethod
    def execute_price_prediction(cls, specs: dict) -> dict[str, Any]:
        area = specs.get("area")
        if not area or area <= 0:
            return {
                "success": False,
                "missing_info": "area",
                "specs": specs,
                "message": "Vui lòng cung cấp diện tích sử dụng (m²) để mô hình AI định giá chính xác.",
            }

        city = specs.get("city")
        if not city:
            return {
                "success": False,
                "missing_info": "city",
                "raw_location": specs.get("raw_location"),
                "specs": specs,
                "message": "Vui lòng cung cấp Tỉnh/Thành phố hoặc Quận/Huyện để mô hình AI định giá chính xác.",
            }

        # Đảm bảo mô hình AI mới nhất đã sẵn sàng (không tự tạo giá giả nếu chưa train)
        try:
            bundle = load_model()
        except Exception as e:
            return {"success": False, "error": str(e), "specs": specs}

        hierarchy = get_model_location_hierarchy()
        cities = hierarchy.get("cities") or []
        matched_city = next((c for c in cities if c.lower() == city.lower()), None)
        if not matched_city:
            return {
                "success": False,
                "unsupported_region": True,
                "city": city,
                "supported_cities": cities,
                "specs": specs,
            }

        # Match district / ward strictly from model hierarchy
        dist_list = hierarchy["districts_by_city"].get(matched_city, [])
        raw_dist = specs.get("district") or ""
        norm_dist = normalize_district(raw_dist, matched_city) if raw_dist else ""
        matched_dist = next((d for d in dist_list if d.lower() == norm_dist.lower()), "")

        ward_input = specs.get("ward") or ""
        matched_ward = ""
        if ward_input and matched_dist:
            w_list = hierarchy["wards_by_city_district"].get(matched_city, {}).get(matched_dist, [])
            w_clean = normalize_ward(ward_input)
            matched_ward = next((w for w in w_list if w.lower() == w_clean.lower()), "")
        elif ward_input:
            w_list = hierarchy["wards_by_city"].get(matched_city, [])
            w_clean = normalize_ward(ward_input)
            matched_ward = next((w for w in w_list if w.lower() == w_clean.lower()), "")

        form_data = {
            "city": matched_city,
            "district": matched_dist,
            "ward": matched_ward,
            "street": specs.get("street") or "",
            "area": float(area),
            "bedrooms": int(specs.get("bedrooms") or 0),
            "bathrooms": int(specs.get("bathrooms") or 0),
            "floors": int(specs.get("floors") or 1),
            "frontage": specs.get("frontage") or "",
            "road_width": specs.get("road_width") or "",
            "direction": specs.get("direction") or "",
            "house_type": specs.get("house_type") or "nha_pho",
        }

        try:
            pred_res = predict_price(form_data, allow_unknown_ward=True)
        except Exception as e:
            return {"success": False, "error": str(e), "specs": specs}

        # Lấy thống kê THỰC TẾ từ dataset để đối chiếu (tách bạch rõ với giá AI dự đoán!)
        area_ref = None
        if matched_dist:
            d_stats = get_cached_district_stats(matched_city).get(matched_dist)
            if d_stats:
                area_ref = {
                    "scope": f"{matched_dist}, {matched_city}",
                    "count": d_stats["count"],
                    "avg_price": d_stats["avg_price"],
                    "median_price": d_stats["median_price"],
                    "q25": d_stats["q25"],
                    "q75": d_stats["q75"],
                    "avg_ppm": d_stats["avg_price_per_m2"],
                    "median_ppm": d_stats["median_price_per_m2"],
                }
        if area_ref is None:
            c_stats = get_cached_city_stats(matched_city)
            if c_stats:
                area_ref = {
                    "scope": f"Toàn {matched_city}",
                    "count": c_stats["count"],
                    "avg_price": c_stats["avg_price"],
                    "median_price": c_stats["median_price"],
                    "q25": c_stats["q25"],
                    "q75": c_stats["q75"],
                    "avg_ppm": c_stats["avg_price_per_m2"],
                    "median_ppm": c_stats["median_price_per_m2"],
                }

        active_entry = get_active_model_entry() or {}
        metrics = active_entry.get("metrics") or bundle.get("metrics") or {}

        result: dict[str, Any] = {
            "success": True,
            "price": pred_res["price"],
            "price_formatted": cls.format_currency_vnd(pred_res["price"]),
            "ppm_formatted": cls.format_ppm(pred_res["price"] / max(float(area), 1.0)),
            "city": matched_city,
            "district": pred_res.get("district") or matched_dist,
            "ward": matched_ward,
            "is_city_level": (not matched_dist and not matched_ward),
            "area": float(area),
            "bedrooms": specs.get("bedrooms"),
            "bathrooms": specs.get("bathrooms"),
            "floors": specs.get("floors"),
            "street": specs.get("street"),
            "house_type": specs.get("house_type"),
            "algorithm": pred_res["algorithm"],
            "model_id": pred_res.get("model_id") or active_entry.get("model_id") or "N/A",
            "model_mae": metrics.get("mae"),
            "model_smape": metrics.get("smape"),
            "model_r2_price": metrics.get("r2_price"),
            "model_r2_log": metrics.get("r2_log"),
            "confidence": pred_res["confidence"],
            "area_dataset_stats": area_ref,
            "specs": specs,
        }

        user_price = specs.get("user_price")
        if user_price and user_price > 0 and pred_res["price"] > 0:
            diff_pct = (user_price - pred_res["price"]) / pred_res["price"] * 100.0
            result["user_price"] = user_price
            result["diff_pct"] = round(diff_pct, 1)
            if abs(diff_pct) <= 10.0:
                result["price_evaluation"] = (
                    f"Mức giá {cls.format_currency_vnd(user_price)} sát với định giá AI ({cls.format_currency_vnd(pred_res['price'])}, chênh {diff_pct:+.1f}%)."
                )
            elif diff_pct > 10.0:
                result["price_evaluation"] = (
                    f"Mức giá {cls.format_currency_vnd(user_price)} CAO HƠN khoảng {abs(diff_pct):.1f}% so với định giá AI ({cls.format_currency_vnd(pred_res['price'])}). Nên thương lượng thêm."
                )
            else:
                result["price_evaluation"] = (
                    f"Mức giá {cls.format_currency_vnd(user_price)} THẤP HƠN khoảng {abs(diff_pct):.1f}% so với định giá AI ({cls.format_currency_vnd(pred_res['price'])}). Cần kiểm tra thêm pháp lý, hiện trạng và hẻm/đường."
                )
        return result

    @classmethod
    def execute_market_analysis(cls, specs: dict) -> dict[str, Any] | None:
        city = specs.get("city")
        district = specs.get("district")
        ward = specs.get("ward")

        # Global overview if no city specified
        if not city:
            ds_stats = get_cached_stats()
            all_cities = get_cached_city_stats()
            top_cities = sorted(all_cities.values(), key=lambda x: x["count"], reverse=True)[:8]
            return {
                "scope": "global",
                "title": f"Tổng quan thị trường ({len(all_cities)} Tỉnh/TP trong Dataset)",
                "total": ds_stats.get("sales_count", 0),
                "avg_price": ds_stats.get("avg_price", 0),
                "median_price": ds_stats.get("median_price", 0),
                "avg_ppm": ds_stats.get("avg_price_per_m2", 0),
                "top_cities": top_cities,
            }

        c_stats = get_cached_city_stats(city)
        if not c_stats:
            return {"scope": "unsupported", "city": city}

        # Ward-level stats
        if district and ward:
            d_map = get_cached_district_stats(c_stats["city"])
            norm_d = normalize_district(district, c_stats["city"])
            d_st = d_map.get(norm_d) or next((v for k, v in d_map.items() if k.lower() == norm_d.lower()), None)
            if d_st:
                w_map = d_st.get("ward_stats") or {}
                w_clean = normalize_ward(ward)
                w_st = w_map.get(w_clean) or next((v for k, v in w_map.items() if k.lower() == w_clean.lower()), None)
                if w_st:
                    return {"scope": "ward", "city": c_stats["city"], "district": d_st["district"], "stats": w_st}

        # District-level stats
        if district:
            d_map = get_cached_district_stats(c_stats["city"])
            norm_d = normalize_district(district, c_stats["city"])
            d_st = d_map.get(norm_d) or next((v for k, v in d_map.items() if k.lower() == norm_d.lower()), None)
            if d_st:
                return {"scope": "district", "city": c_stats["city"], "stats": d_st}

        # City-level stats (including bedrooms, segments, area_buckets, property_types, top & cheapest districts)
        d_map = get_cached_district_stats(c_stats["city"])
        valid_dists = [v for v in d_map.values() if v.get("count", 0) >= 10]
        if not valid_dists:
            valid_dists = list(d_map.values())
        cheapest_d = sorted(valid_dists, key=lambda x: x["median_price"])[:5]
        priciest_d = sorted(valid_dists, key=lambda x: x["median_price"], reverse=True)[:5]

        bed_info = None
        if specs.get("bedrooms"):
            bed_info = (c_stats.get("bedrooms") or {}).get(str(specs["bedrooms"]))

        return {
            "scope": "city",
            "city": c_stats["city"],
            "stats": c_stats,
            "bedroom_requested": specs.get("bedrooms"),
            "bedroom_stats": bed_info,
            "cheapest_districts": cheapest_d,
            "priciest_districts": priciest_d,
        }

    @classmethod
    def execute_comparison(cls, specs: dict, text: str) -> dict[str, Any]:
        cities = specs.get("cities") or []
        districts = specs.get("districts") or []
        t_low = text.lower()

        # Case 1: Compare 2+ cities
        if len(cities) >= 2:
            items = []
            for c in cities[:5]:
                st = get_cached_city_stats(c)
                if st:
                    items.append({
                        "name": st["city"],
                        "count": st["count"],
                        "avg_price": st["avg_price"],
                        "median_price": st["median_price"],
                        "min_price": st["min_price"],
                        "max_price": st["max_price"],
                        "avg_ppm": st["avg_price_per_m2"],
                        "median_ppm": st["median_price_per_m2"],
                        "avg_area": st["avg_area"],
                    })
            return {"kind": "cities", "items": items}

        # Case 2: Compare 2+ districts
        if len(districts) >= 2:
            target_city = cities[0] if cities else "Tp Hồ Chí Minh"
            d_map = get_cached_district_stats(target_city)
            items = []
            for d in districts[:5]:
                nd = normalize_district(d, target_city)
                st = d_map.get(nd) or next((v for k, v in d_map.items() if k.lower() == nd.lower()), None)
                if st:
                    items.append({
                        "name": st["district"],
                        "city": target_city,
                        "count": st["count"],
                        "avg_price": st["avg_price"],
                        "median_price": st["median_price"],
                        "min_price": st["min_price"],
                        "max_price": st["max_price"],
                        "avg_ppm": st["avg_price_per_m2"],
                        "median_ppm": st["median_price_per_m2"],
                        "avg_area": st["avg_area"],
                    })
            return {"kind": "districts", "city": target_city, "items": items}

        # Case 3: Central vs Suburban comparison or cheapest/priciest districts of a city
        target_city = cities[0] if cities else "Tp Hồ Chí Minh"
        d_map = get_cached_district_stats(target_city)
        if d_map:
            valid = [v for v in d_map.values() if v.get("count", 0) >= 10] or list(d_map.values())
            sorted_d = sorted(valid, key=lambda x: x["median_price"])
            return {
                "kind": "district_ranking",
                "city": target_city,
                "lowest": sorted_d[:5],
                "highest": sorted_d[-5:][::-1],
                "is_center_vs_suburb": bool(re.search(r"trung tâm.*ngoại thành|ngoại thành.*trung tâm", t_low)),
            }

        return {"kind": "empty", "items": []}

    @classmethod
    def execute_budget_advice(cls, specs: dict) -> dict[str, Any]:
        budget = float(specs.get("user_price") or 0)
        if budget <= 0:
            return {"budget": 0, "matches": []}

        city = specs.get("city")
        matches = []

        if city:
            d_map = get_cached_district_stats(city)
            for d_st in d_map.values():
                if d_st.get("count", 0) < 3:
                    continue
                if d_st["q25"] <= budget * 1.15:
                    est_area = round(budget / max(d_st["median_price_per_m2"], 1.0), 1)
                    matches.append({
                        "label": f"{d_st['district']}, {city}",
                        "city": city,
                        "district": d_st["district"],
                        "count": d_st["count"],
                        "median_price": d_st["median_price"],
                        "q25": d_st["q25"],
                        "median_ppm": d_st["median_price_per_m2"],
                        "est_area": max(15.0, min(500.0, est_area)),
                        "fit": "Rất phù hợp" if d_st["median_price"] <= budget else "Phù hợp phân khúc thấp (Q25)",
                    })
            matches.sort(key=lambda x: (0 if x["median_price"] <= budget else 1, x["median_price"]))
            city_st = get_cached_city_stats(city)
            typical_area = round(budget / max(city_st["median_price_per_m2"], 1.0), 1) if city_st else None
            return {
                "budget": budget,
                "city": city,
                "city_median_ppm": city_st.get("median_price_per_m2") if city_st else None,
                "typical_area": typical_area,
                "matches": matches[:8],
            }

        # Toàn bộ các tỉnh/TP trong Dataset
        all_cities = get_cached_city_stats()
        for c_st in all_cities.values():
            if c_st.get("count", 0) < 10:
                continue
            if c_st["q25"] <= budget * 1.15:
                est_area = round(budget / max(c_st["median_price_per_m2"], 1.0), 1)
                matches.append({
                    "label": c_st["city"],
                    "city": c_st["city"],
                    "count": c_st["count"],
                    "median_price": c_st["median_price"],
                    "q25": c_st["q25"],
                    "median_ppm": c_st["median_price_per_m2"],
                    "est_area": max(15.0, min(500.0, est_area)),
                    "fit": "Rất phù hợp" if c_st["median_price"] <= budget else "Có nguồn cung phân khúc thấp (Q25)",
                })
        matches.sort(key=lambda x: (0 if x["median_price"] <= budget else 1, x["median_price"]))
        return {"budget": budget, "city": None, "matches": matches[:8]}

    @classmethod
    def execute_house_search(cls, specs: dict, query_text: str = "") -> list[dict]:
        """Tìm nhà mẫu thực tế từ MySQL (nếu có bản ghi khớp tiêu chí)."""
        results = []
        try:
            where_clauses = ["1=1"]
            params: list[Any] = []
            if specs.get("city"):
                c_short = specs["city"].replace("Tp ", "").replace("TP. ", "").strip()
                where_clauses.append("(city LIKE %s OR city LIKE %s OR title LIKE %s)")
                params.extend([f"%{specs['city']}%", f"%{c_short}%", f"%{c_short}%"])
            if specs.get("district"):
                d_clean = re.sub(r"^(quận|huyện|thành phố|thị xã|tp\.?)\s+", "", specs["district"].lower()).strip()
                where_clauses.append("(district LIKE %s OR title LIKE %s OR street LIKE %s)")
                params.extend([f"%{d_clean}%", f"%{specs['district']}%", f"%{d_clean}%"])
            if specs.get("user_price"):
                if "dưới" in query_text.lower() or "duoi" in query_text.lower():
                    where_clauses.append("price <= %s")
                    params.append(float(specs["user_price"]))
                else:
                    where_clauses.append("price BETWEEN %s AND %s")
                    params.extend([float(specs["user_price"]) * 0.7, float(specs["user_price"]) * 1.3])
            if specs.get("area"):
                where_clauses.append("area >= %s")
                params.append(float(specs["area"]) * (1.0 if "trên" in query_text.lower() else 0.8))
            if specs.get("bedrooms"):
                where_clauses.append("bedrooms >= %s")
                params.append(int(specs["bedrooms"]))

            sql = f"SELECT * FROM houses WHERE {' AND '.join(where_clauses)} ORDER BY id DESC LIMIT 5"
            with get_cursor() as (cursor, _):
                cursor.execute(sql, tuple(params))
                for r in cursor.fetchall() or []:
                    results.append({
                        "id": r.get("id"),
                        "title": r.get("title") or "Bất động sản",
                        "city": r.get("city") or "",
                        "district": r.get("district") or "",
                        "street": r.get("street") or "",
                        "area": float(r.get("area") or 0),
                        "price": float(r.get("price") or 0),
                        "price_formatted": cls.format_currency_vnd(float(r.get("price") or 0)),
                        "bedrooms": int(r.get("bedrooms") or 0),
                        "bathrooms": int(r.get("bathrooms") or 0),
                        "house_type": r.get("house_type") or "Nhà riêng",
                    })
        except Exception:
            pass
        return results

    @classmethod
    def execute_investment_analysis(cls, price: float, rent_monthly: float | None = None, loan_ratio: float = 0.7, loan_years: int = 15, interest_rate: float = 8.5) -> dict:
        if not rent_monthly or rent_monthly <= 0:
            rent_monthly = max(5_000_000, price * 0.0035) if price > 0 else 15_000_000
        annual_rent = rent_monthly * 12.0
        rental_yield = (annual_rent / price) * 100.0 if price > 0 else 0.0
        payback_years = (price / annual_rent) if annual_rent > 0 else 0.0

        loan_amount = price * loan_ratio
        down_payment = price - loan_amount
        mr = (interest_rate / 100.0) / 12.0
        n = loan_years * 12
        monthly_payment = (loan_amount * (mr * (1 + mr) ** n) / ((1 + mr) ** n - 1)) if (mr > 0 and n > 0) else (loan_amount / max(1, n))

        return {
            "success": True,
            "rental": {
                "rent_monthly_formatted": cls.format_currency_vnd(rent_monthly),
                "annual_rent_formatted": cls.format_currency_vnd(annual_rent),
                "yield_pct": round(rental_yield, 2),
                "payback_years": round(payback_years, 1),
                "comment": (
                    "Tỷ suất sinh lời tốt (≥ 4.5%/năm), dòng tiền cho thuê ổn định."
                    if rental_yield >= 4.5 else
                    "Tỷ suất cho thuê ở mức trung bình, phù hợp mục tiêu ở thực hoặc nắm giữ dài hạn."
                ),
            },
            "mortgage": {
                "loan_ratio": int(loan_ratio * 100),
                "down_payment_formatted": cls.format_currency_vnd(down_payment),
                "loan_amount_formatted": cls.format_currency_vnd(loan_amount),
                "loan_years": loan_years,
                "interest_rate": interest_rate,
                "monthly_payment_formatted": cls.format_currency_vnd(monthly_payment),
            },
        }

    @classmethod
    def execute_explanation(cls, specs: dict) -> dict[str, Any]:
        entry = get_active_model_entry()
        if not entry:
            return {"available": False, "model_name": "Chưa kích hoạt mô hình"}
        m = entry.get("metrics") or {}
        return {
            "available": True,
            "model_id": entry.get("model_id"),
            "model_name": entry.get("algorithm_display") or get_algorithm_display(entry.get("algorithm", "")),
            "city_count": entry.get("city_count", 0),
            "r2_price": m.get("r2_price"),
            "r2_log": m.get("r2_log"),
            "mae": m.get("mae"),
            "rmse": m.get("rmse"),
            "smape": m.get("smape"),
            "smearing_factor": m.get("smearing_factor"),
            "area_effect": "Diện tích (`area`, `log_area`) và tổng diện tích sàn ước tính (`area × floors`) là nhóm yếu tố quyết định mạnh nhất đến giá nhà.",
            "location_effect": "Vị trí phân cấp (`Tỉnh/TP` → `Quận/Huyện` → `Phường/Xã` → `Tuyến đường`) được mã hóa bằng Target Encoding có cross-validation nội bộ.",
            "structure_effect": "Số tầng, số phòng ngủ, số WC, mặt tiền, độ rộng đường và loại hình (`Nhà` / `Biệt thự`) giúp mô hình phân biệt phân khúc thấp – trung – cao.",
        }

    # ── 5. XỬ LÝ CHÍNH & SINH CÂU TRẢ LỜI ────────────────────────────────────

    @classmethod
    def process_message(cls, user_message: str, history_messages: list[dict] | None = None) -> dict[str, Any]:
        history_messages = history_messages or []
        raw_specs = cls.extract_property_specs(user_message)
        specs = cls._resolve_context_with_history(raw_specs, user_message, history_messages)
        intents = cls.detect_intents(user_message, specs)

        metadata: dict[str, Any] = {"specs": specs, "intents": [k for k, v in intents.items() if v]}
        tool_context: list[str] = []

        # 1. Dự đoán giá bằng mô hình AI mới nhất
        if intents["predict"]:
            pred = cls.execute_price_prediction(specs)
            if pred.get("success"):
                metadata["prediction"] = pred
                tool_context.append(
                    f"[AI ML PREDICTION - {pred['model_id']} ({pred['algorithm']})]\n"
                    f"- Khu vực: {pred.get('ward') or ''} {pred.get('district') or ''} {pred['city']}\n"
                    f"- Diện tích: {pred['area']} m² | Giá AI dự đoán: {pred['price_formatted']} ({pred['ppm_formatted']})\n"
                    f"- Sai số thực nghiệm mô hình: MAE={cls.format_currency_vnd(pred['model_mae'] or 0)}, sMAPE={pred['model_smape']}%, R²={pred['model_r2_price']}"
                )
            elif pred.get("unsupported_region"):
                metadata["unsupported_region"] = pred
            elif pred.get("missing_info") == "city":
                metadata["missing_location"] = pred
            elif pred.get("missing_info") == "area":
                metadata["missing_area"] = pred
            elif pred.get("error"):
                metadata["prediction_error"] = pred["error"]

        # 2. So sánh khu vực (từ Dataset thực tế)
        if intents["compare"]:
            cmp_data = cls.execute_comparison(specs, user_message)
            metadata["comparison"] = cmp_data
            tool_context.append(f"[DATASET COMPARISON]: {cmp_data}")

        # 3. Tư vấn ngân sách (từ Dataset thực tế)
        if intents["budget"]:
            b_data = cls.execute_budget_advice(specs)
            metadata["budget"] = b_data
            tool_context.append(f"[BUDGET ADVICE]: {b_data}")

        # 4. Thống kê mặt bằng giá / thị trường (từ Dataset thực tế)
        if intents["market"] and not intents["compare"]:
            m_data = cls.execute_market_analysis(specs)
            if m_data:
                metadata["market"] = m_data
                tool_context.append(f"[MARKET STATS]: {m_data.get('scope')} {m_data.get('city', '')}")

        # 5. Tìm nhà mẫu trong MySQL
        if intents["search"]:
            houses = cls.execute_house_search(specs, user_message)
            if houses:
                metadata["houses"] = houses

        # 6. Phân tích đầu tư / vay trả góp
        if intents["invest"]:
            target_price = specs.get("user_price") or (metadata.get("prediction", {}).get("price")) or 4_000_000_000
            m_rent = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:triệu|trieu|tr)\s*(?:/|\s+)?(?:tháng|thang)", user_message.lower())
            rent_val = float(m_rent.group(1).replace(",", ".")) * 1_000_000 if m_rent else None
            m_loan = re.search(r"(\d+)\s*%", user_message)
            loan_ratio = (float(m_loan.group(1)) / 100.0) if m_loan else 0.7
            m_years = re.search(r"(\d+)\s*năm", user_message.lower())
            loan_years = int(m_years.group(1)) if m_years else 15
            metadata["investment"] = cls.execute_investment_analysis(
                target_price, rent_monthly=rent_val, loan_ratio=min(0.9, max(0.1, loan_ratio)), loan_years=max(1, min(35, loan_years))
            )

        # 7. Giải thích mô hình
        if intents["explain"]:
            metadata["explanation"] = cls.execute_explanation(specs)

        # 8. Tư vấn đánh đổi trung tâm vs ngoại thành (dùng số liệu thực TP.HCM)
        if intents["tradeoff"]:
            metadata["tradeoff"] = cls.execute_comparison({"cities": ["Tp Hồ Chí Minh"], "districts": []}, "trung tâm ngoại thành")

        if intents["buying_tips"]:
            metadata["buying_tips"] = True

        # Gọi OpenAI LLM nếu đã cấu hình API Key
        llm_cfg = cls._get_llm_config()
        if llm_cfg["api_key"]:
            try:
                ai_text = cls._call_openai_api(user_message, history_messages, "\n\n".join(tool_context), llm_cfg)
                if ai_text and ai_text.strip():
                    return {"role": "assistant", "message": ai_text, "metadata": metadata, "provider": "openai"}
            except Exception as llm_err:
                print(f"[WARN] OpenAI API error: {llm_err}, falling back to builtin engine.")
                metadata["llm_fallback_reason"] = str(llm_err)
        else:
            metadata["llm_notice"] = "Đang dùng AI nội bộ kết nối trực tiếp Dataset chính thức & mô hình ML đang hoạt động (chưa cấu hình OPENAI_API_KEY)."

        reply = cls._render_response(user_message, specs, intents, metadata)
        return {"role": "assistant", "message": reply, "metadata": metadata, "provider": "builtin_ai"}

    @classmethod
    def _call_openai_api(cls, user_message: str, history: list[dict], tool_context: str, config: dict) -> str:
        from openai import OpenAI
        client = OpenAI(api_key=config["api_key"], base_url=config["base_url"])
        ds_stats = get_cached_stats()
        active = get_active_model_entry() or {}
        system_prompt = (
            f"Bạn là Chuyên viên AI Tư vấn Bất động sản của HousePrice AI.\n"
            f"- Dataset chính thức: database/dataset.csv ({ds_stats.get('sales_count', 0):,} tin sạch, {ds_stats.get('cities_count', 0)} Tỉnh/TP).\n"
            f"- Mô hình đang hoạt động: {active.get('model_id', 'Chưa kích hoạt')} ({active.get('algorithm_display', 'N/A')}).\n"
            f"NGUYÊN TẮC: Chỉ dùng đúng số liệu hệ thống cung cấp; không bịa giá hoặc xu hướng tăng/giảm theo thời gian; "
            f"phân biệt rõ Giá AI dự đoán và Giá thống kê từ Dataset; trả lời rõ ràng bằng tiếng Việt Markdown."
        )
        if tool_context:
            system_prompt += f"\n\nDỮ LIỆU HỆ THỐNG:\n{tool_context}"
        messages = [{"role": "system", "content": system_prompt}]
        for h in history[-6:]:
            if h.get("role") in ("user", "assistant") and h.get("message"):
                messages.append({"role": h["role"], "content": h["message"]})
        messages.append({"role": "user", "content": user_message})
        resp = client.chat.completions.create(model=config["model"], messages=messages, temperature=0.4, max_tokens=900, timeout=20.0)
        return resp.choices[0].message.content or ""

    @classmethod
    def _render_response(cls, user_msg: str, specs: dict, intents: dict, metadata: dict) -> str:
        parts: list[str] = []

        # 1. Định giá AI
        if "prediction" in metadata:
            p = metadata["prediction"]
            loc_parts = [x for x in (p.get("ward"), p.get("district"), p["city"]) if x]
            loc_str = ", ".join(loc_parts)
            inputs_used = [f"Diện tích: **{p['area']:g} m²**"]
            if p.get("bedrooms"):
                inputs_used.append(f"{p['bedrooms']} PN")
            if p.get("bathrooms"):
                inputs_used.append(f"{p['bathrooms']} WC")
            if p.get("floors"):
                inputs_used.append(f"{p['floors']} tầng")
            if p.get("street"):
                inputs_used.append(f"Đường {p['street']}")
            if p.get("house_type"):
                inputs_used.append(f"Loại: {p['house_type']}")

            block = [
                f"### 🎯 Kết quả Định giá từ Mô hình AI",
                f"- **Giá nhà AI dự đoán:** **{p['price_formatted']}** *(≈ {p['ppm_formatted']})*",
                f"- **Khu vực:** {loc_str}" + (" *(mặt bằng chung toàn tỉnh/TP)*" if p["is_city_level"] else ""),
                f"- **Đầu vào đã sử dụng:** {' • '.join(inputs_used)}",
                f"- **Mô hình AI:** `{p['model_id']}` (**{p['algorithm']}** • R² thực `{p['model_r2_price']}` • R² log `{p['model_r2_log']}`)",
            ]
            if p.get("model_mae") or p.get("model_smape"):
                block.append(
                    f"- **Lưu ý sai số thực nghiệm:** MAE toàn tập test = **{cls.format_currency_vnd(p['model_mae'] or 0)}**, "
                    f"sMAPE = **{p['model_smape']}%**. *(Hệ thống không tự bịa khoảng tin cậy giả.)*"
                )
            if p.get("area_dataset_stats"):
                st = p["area_dataset_stats"]
                block.append(
                    f"> **📊 Đối chiếu thống kê thực tế từ Dataset ({st['scope']} — {st['count']:,} tin):** "
                    f"Trung vị **{cls.format_currency_vnd(st['median_price'])}**, "
                    f"khoảng phổ biến (Q25–Q75): **{cls.format_currency_vnd(st['q25'])} – {cls.format_currency_vnd(st['q75'])}**, "
                    f"đơn giá TB **{cls.format_ppm(st['avg_ppm'])}**."
                )
            if p.get("price_evaluation"):
                block.append(f"> **💡 So sánh giá bạn nêu:** {p['price_evaluation']}")
            parts.append("\n".join(block))

        elif "prediction_error" in metadata:
            parts.append(
                f"### ⚠️ Mô hình AI chưa sẵn sàng\n\n"
                f"Không thể thực hiện định giá lúc này: `{metadata['prediction_error']}`.\n\n"
                f"Hệ thống **không tự tạo giá dự đoán giả**. Quản trị viên vui lòng kiểm tra hoặc huấn luyện lại mô hình tại `/admin/train`."
            )
        elif "unsupported_region" in metadata:
            u = metadata["unsupported_region"]
            sample_c = ", ".join((u.get("supported_cities") or [])[:12])
            parts.append(
                f"### ⚠️ Khu vực chưa có trong dữ liệu huấn luyện\n\n"
                f"Hiện tại Dataset chính thức (`database/dataset.csv`) chưa có dữ liệu cho **{u['city']}**, nên mô hình AI không thể định giá đáng tin cậy tại khu vực này.\n\n"
                f"Hệ thống hiện hỗ trợ **{len(u.get('supported_cities') or [])} tỉnh/thành phố**, ví dụ: {sample_c}…"
            )
        elif "missing_location" in metadata:
            a_val = specs.get("area")
            parts.append(
                f"### 📍 Bạn muốn định giá ở khu vực nào?\n\n"
                f"Tôi đã ghi nhận diện tích **{a_val:g} m²**. Giá bất động sản chênh lệch rất lớn theo vị trí, vì vậy bạn vui lòng cho biết thêm **Tỉnh/Thành phố, Quận/Huyện (hoặc Phường/Xã)** để AI gọi đúng mô hình định giá nhé!"
                if a_val else
                "### 📍 Vui lòng cung cấp vị trí & diện tích\n\nBạn muốn định giá hoặc tìm hiểu giá nhà tại **Tỉnh/Thành phố, Quận/Huyện** nào?"
            )
        elif "missing_area" in metadata:
            loc_str = ", ".join(x for x in (specs.get("district"), specs.get("city")) if x)
            parts.append(
                f"### 📐 Cần thêm diện tích để định giá chính xác\n\n"
                f"Tôi đã ghi nhận khu vực **{loc_str}**. Bạn vui lòng cung cấp **diện tích sử dụng (m²)** (và số phòng ngủ/tầng nếu có) để mô hình AI định giá sát nhất."
            )

        # 2. So sánh khu vực
        if "comparison" in metadata:
            cmp = metadata["comparison"]
            if cmp.get("kind") in ("cities", "districts") and cmp.get("items"):
                items = cmp["items"]
                sorted_it = sorted(items, key=lambda x: x["median_price"], reverse=True)
                lines = [f"### ⚖️ So sánh Giá Nhà Thực tế từ Dataset ({'Tỉnh/TP' if cmp['kind'] == 'cities' else 'Quận/Huyện'})"]
                for it in sorted_it:
                    lines.append(
                        f"- **{it['name']}** ({it['count']:,} tin): Trung vị **{cls.format_currency_vnd(it['median_price'])}** | "
                        f"TB **{cls.format_currency_vnd(it['avg_price'])}** | Đơn giá TB **{cls.format_ppm(it['avg_ppm'])}** | "
                        f"Biên độ: {cls.format_currency_vnd(it['min_price'])} – {cls.format_currency_vnd(it['max_price'])}"
                    )
                if len(sorted_it) >= 2 and sorted_it[-1]["median_price"] > 0:
                    diff_pct = (sorted_it[0]["median_price"] - sorted_it[-1]["median_price"]) / sorted_it[-1]["median_price"] * 100
                    lines.append(
                        f"> **📌 Nhận định:** **{sorted_it[-1]['name']}** có mức giá trung vị thấp hơn; "
                        f"**{sorted_it[0]['name']}** cao hơn khoảng **{diff_pct:.1f}%** so với {sorted_it[-1]['name']}."
                    )
                small_note = [it["name"] for it in sorted_it if it["count"] < 50]
                if small_note:
                    lines.append(f"> *Lưu ý mẫu ít:* {', '.join(small_note)} có dưới 50 tin trong Dataset, số liệu mang tính tham khảo.")
                parts.append("\n".join(lines))
            elif cmp.get("kind") == "district_ranking":
                lines = [f"### ⚖️ Chênh lệch Giá giữa các Khu vực tại **{cmp['city']}** *(Dữ liệu Dataset)*"]
                lines.append("**Top khu vực giá cao nhất (trung vị):**")
                for d in cmp["highest"]:
                    lines.append(f"- {d['district']}: **{cls.format_currency_vnd(d['median_price'])}** ({cls.format_ppm(d['median_price_per_m2'])} • {d['count']:,} tin)")
                lines.append("**Top khu vực giá thấp nhất (trung vị):**")
                for d in cmp["lowest"]:
                    lines.append(f"- {d['district']}: **{cls.format_currency_vnd(d['median_price'])}** ({cls.format_ppm(d['median_price_per_m2'])} • {d['count']:,} tin)")
                if cmp["highest"] and cmp["lowest"] and cmp["lowest"][0]["median_price"] > 0:
                    ratio = cmp["highest"][0]["median_price"] / cmp["lowest"][0]["median_price"]
                    lines.append(f"> **Chênh lệch:** Khu vực cao nhất (**{cmp['highest'][0]['district']}**) có giá trung vị gấp khoảng **{ratio:.1f} lần** khu vực thấp nhất (**{cmp['lowest'][0]['district']}**).")
                if cmp.get("is_center_vs_suburb"):
                    lines.append(
                        "\n**Gợi ý chọn lựa:** Nhà **nhỏ ở trung tâm** phù hợp nếu ưu tiên đi lại, kinh doanh và thanh khoản; "
                        "nhà **rộng ở ngoại thành** phù hợp nếu ưu tiên không gian sống cho gia đình trong cùng ngân sách."
                    )
                parts.append("\n".join(lines))

        # 3. Tư vấn ngân sách
        if "budget" in metadata:
            b = metadata["budget"]
            scope = f"tại **{b['city']}**" if b.get("city") else "trên các tỉnh/thành phố trong Dataset"
            lines = [f"### 💰 Tư vấn Khu vực theo Ngân sách **{cls.format_currency_vnd(b['budget'])}** ({scope})"]
            if b.get("typical_area"):
                lines.append(f"- Với đơn giá trung vị của {b['city']} (**{cls.format_ppm(b['city_median_ppm'])}**), ngân sách này tương ứng diện tích ước tính khoảng **{b['typical_area']:g} m²**.")
            if b.get("matches"):
                for m in b["matches"]:
                    lines.append(
                        f"- **{m['label']}** ({m['count']:,} tin) — {m['fit']}: Trung vị **{cls.format_currency_vnd(m['median_price'])}**, "
                        f"Q25 **{cls.format_currency_vnd(m['q25'])}**, đơn giá trung vị **{cls.format_ppm(m['median_ppm'])}** (≈ **{m['est_area']:g} m²**)."
                    )
            else:
                lines.append("Không tìm thấy khu vực nào trong Dataset có phân khúc Q25 nằm trong ngân sách này. Bạn có thể cân nhắc tăng ngân sách hoặc tìm khu vực ngoại thành/tỉnh lân cận.")
            lines.append("> *Số liệu hoàn toàn tổng hợp từ Dataset thực tế hiện tại.*")
            parts.append("\n".join(lines))

        # 4. Thống kê mặt bằng giá / thị trường
        if "market" in metadata:
            mk = metadata["market"]
            sc = mk.get("scope")
            if sc == "unsupported":
                parts.append(f"### ⚠️ Chưa có dữ liệu thị trường cho **{mk['city']}**\n\nDataset chính thức hiện chưa có tin bán hợp lệ tại khu vực này.")
            elif sc == "global":
                lines = [
                    f"### 📊 {mk['title']}",
                    f"- Tổng số tin bán sạch: **{mk['total']:,}** | Giá TB: **{cls.format_currency_vnd(mk['avg_price'])}** | Trung vị: **{cls.format_currency_vnd(mk['median_price'])}** | Đơn giá TB: **{cls.format_ppm(mk['avg_ppm'])}**",
                    "**Các tỉnh/thành phố có nhiều dữ liệu nhất:**",
                ]
                for c in mk["top_cities"]:
                    lines.append(f"- **{c['city']}** ({c['count']:,} tin): Trung vị **{cls.format_currency_vnd(c['median_price'])}**, đơn giá TB **{cls.format_ppm(c['avg_price_per_m2'])}**")
                lines.append("> *Lưu ý: Thống kê dựa trên dữ liệu tin đăng hiện có, không khẳng định xu hướng tăng/giảm theo thời gian.*")
                parts.append("\n".join(lines))
            elif sc == "ward":
                st = mk["stats"]
                parts.append(
                    f"### 📊 Mặt bằng giá Phường **{st['ward']}**, {mk['district']}, {mk['city']} *(Dataset)*\n"
                    f"- Số mẫu: **{st['count']:,} tin**\n"
                    f"- Giá trung vị: **{cls.format_currency_vnd(st['median_price'])}** | TB: **{cls.format_currency_vnd(st['avg_price'])}**\n"
                    f"- Biên độ: **{cls.format_currency_vnd(st['min_price'])} – {cls.format_currency_vnd(st['max_price'])}**\n"
                    f"- Đơn giá TB: **{cls.format_ppm(st['avg_price_per_m2'])}**"
                )
            elif sc == "district":
                st = mk["stats"]
                lines = [
                    f"### 📊 Mặt bằng giá **{st['district']}**, {mk['city']} *(Dataset — {st['count']:,} tin)*",
                    f"- Giá trung vị: **{cls.format_currency_vnd(st['median_price'])}** | TB: **{cls.format_currency_vnd(st['avg_price'])}**",
                    f"- Khoảng phổ biến (Q25–Q75): **{cls.format_currency_vnd(st['q25'])} – {cls.format_currency_vnd(st['q75'])}**",
                    f"- Biên độ: **{cls.format_currency_vnd(st['min_price'])} – {cls.format_currency_vnd(st['max_price'])}** | Đơn giá TB: **{cls.format_ppm(st['avg_price_per_m2'])}**",
                ]
                if st.get("top_wards"):
                    lines.append("**Một số phường/xã tiêu biểu:**")
                    for w in st["top_wards"][:6]:
                        lines.append(f"- {w['ward']} ({w['count']:,} tin): TB **{cls.format_currency_vnd(w['avg_price'])}** ({cls.format_ppm(w['avg_price_per_m2'])})")
                parts.append("\n".join(lines))
            elif sc == "city":
                st = mk["stats"]
                lines = [
                    f"### 📊 Mặt bằng giá nhà tại **{mk['city']}** *(Dataset — {st['count']:,} tin)*",
                    f"- Giá trung vị: **{cls.format_currency_vnd(st['median_price'])}** | TB: **{cls.format_currency_vnd(st['avg_price'])}**",
                    f"- Khoảng phổ biến (Q25–Q75): **{cls.format_currency_vnd(st['q25'])} – {cls.format_currency_vnd(st['q75'])}**",
                    f"- Biên độ: **{cls.format_currency_vnd(st['min_price'])} – {cls.format_currency_vnd(st['max_price'])}** | Đơn giá TB: **{cls.format_ppm(st['avg_price_per_m2'])}** | DT TB: **{st['avg_area']} m²**",
                ]
                if mk.get("bedroom_requested") and mk.get("bedroom_stats"):
                    bs = mk["bedroom_stats"]
                    lines.append(
                        f"- **Riêng nhà {mk['bedroom_requested']} phòng ngủ ({bs['count']:,} tin):** Trung vị **{cls.format_currency_vnd(bs['median_price'])}**, "
                        f"TB **{cls.format_currency_vnd(bs['avg_price'])}**, DT TB **{bs['avg_area']} m²**."
                    )
                if st.get("segments"):
                    seg_txt = " • ".join(f"{s['label']}: {s['pct']}%" for s in st["segments"] if s["pct"] > 0)
                    lines.append(f"- **Cơ cấu phân khúc:** {seg_txt}")
                if st.get("area_buckets"):
                    ab_txt = " • ".join(f"{a['label']}: {cls.format_currency_vnd(a['median_price'])}" for a in st["area_buckets"])
                    lines.append(f"- **Giá trung vị theo diện tích:** {ab_txt}")
                if st.get("property_types"):
                    pt_txt = " • ".join(f"{p['type']} ({p['count']:,} tin, TV {cls.format_currency_vnd(p['median_price'])})" for p in st["property_types"][:3])
                    lines.append(f"- **Theo loại hình:** {pt_txt}")
                if st["count"] < 50:
                    lines.append(f"> *Lưu ý:* {mk['city']} hiện có ít mẫu ({st['count']} tin) trong Dataset nên số liệu mang tính tham khảo.")
                else:
                    lines.append("> *Thống kê phản ánh mặt bằng giá trong Dataset hiện tại; không khẳng định xu hướng tăng/giảm theo thời gian.*")
                parts.append("\n".join(lines))

        # 5. Tin mẫu từ MySQL
        if "houses" in metadata and metadata["houses"]:
            lines = [f"### 🏡 Nhà mẫu trong cơ sở dữ liệu ({len(metadata['houses'])} căn)"]
            for h in metadata["houses"]:
                lines.append(f"- **{h['title']}** — {h['district']}, {h['city']} • {h['area']:g}m² • **{h['price_formatted']}** ({h['bedrooms']}PN/{h['bathrooms']}WC)")
            parts.append("\n".join(lines))

        # 6. Phân tích đầu tư & vay trả góp
        if "investment" in metadata:
            inv = metadata["investment"]
            r, m = inv["rental"], inv["mortgage"]
            parts.append(
                f"### 💹 Phân tích Đầu tư & Vay trả góp\n"
                f"- **Cho thuê ước tính:** {r['rent_monthly_formatted']}/tháng → Yield **{r['yield_pct']}%/năm**, hoàn vốn ≈ **{r['payback_years']} năm** ({r['comment']})\n"
                f"- **Vay {m['loan_ratio']}% ({m['loan_amount_formatted']}, {m['loan_years']} năm, {m['interest_rate']}%/năm):** Vốn tự có **{m['down_payment_formatted']}**, trả hàng tháng ≈ **{m['monthly_payment_formatted']}**"
            )

        # 7. Giải thích mô hình
        if "explanation" in metadata:
            ex = metadata["explanation"]
            if ex.get("available"):
                parts.append(
                    f"### 🔬 Các yếu tố ảnh hưởng giá nhà *(Mô hình `{ex['model_id']}` — {ex['model_name']})*\n"
                    f"1. **Diện tích & quy mô:** {ex['area_effect']}\n"
                    f"2. **Vị trí địa lý:** {ex['location_effect']}\n"
                    f"3. **Kết cấu & tiện ích:** {ex['structure_effect']}\n"
                    f"- *Hiệu suất thực nghiệm trên tập test:* R² thực `{ex['r2_price']}`, R² log `{ex['r2_log']}`, MAE `{cls.format_currency_vnd(ex['mae'] or 0)}`, sMAPE `{ex['smape']}%`."
                )
            else:
                parts.append("### ⚠️ Chưa có mô hình AI được kích hoạt để giải thích.")

        # 8. Lưu ý mua nhà
        if metadata.get("buying_tips"):
            parts.append(
                "### ✅ Những lưu ý quan trọng trước khi mua nhà\n"
                "1. **Pháp lý:** Kiểm tra sổ hồng/sổ đỏ riêng, quy hoạch, tranh chấp và tình trạng thế chấp.\n"
                "2. **Vị trí & hạ tầng:** Đánh giá độ rộng đường/hẻm, ngập úng, tiện ích xung quanh và khả năng di chuyển.\n"
                "3. **So sánh giá thực tế:** Đối chiếu cả **giá AI dự đoán** và **khoảng giá phổ biến (Q25–Q75)** của khu vực.\n"
                "4. **Tài chính an toàn:** Hạn chế vay quá cao để khoản trả góp hàng tháng không vượt quá 35–40% thu nhập ổn định."
            )

        if not parts:
            ds_stats = get_cached_stats()
            active = get_active_model_entry()
            active_txt = f"`{active['model_id']}` ({active['algorithm_display']})" if active else "Chưa kích hoạt"
            parts.append(
                f"Xin chào! Tôi là **Trợ lý AI Tư vấn Bất động sản HousePrice AI**.\n\n"
                f"Tôi đang kết nối trực tiếp với **Dataset chính thức** (**{ds_stats.get('sales_count', 0):,}** tin, **{ds_stats.get('cities_count', 0)}** Tỉnh/TP) "
                f"và mô hình AI đang hoạt động: {active_txt}.\n\n"
                "Bạn có thể hỏi tôi:\n"
                "- 🎯 **Định giá AI:** *'Nhà 60m² tại Quận 12 giá bao nhiêu?'*\n"
                "- 📊 **Mặt bằng giá:** *'Nhà ở Bình Dương có giá trung bình thế nào?'*\n"
                "- ⚖️ **So sánh khu vực:** *'So sánh giá nhà giữa TP.HCM và Hà Nội'*\n"
                "- 💰 **Tư vấn ngân sách:** *'Tôi có ngân sách 2 tỷ thì nên tìm nhà ở khu vực nào?'*\n"
                "- 💹 **Đầu tư & vay trả góp:** *'Nhà 4 tỷ cho thuê 15 triệu/tháng hoàn vốn bao lâu?'*"
            )

        return "\n\n".join(parts)
