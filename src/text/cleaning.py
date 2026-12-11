# Làm sạch và chuẩn hoá văn bản tiếng Việt
import html
import re
import unicodedata

# Câu mẫu hay gặp trong tin Chợ Tốt (liên hệ, mời chào), lặp ở nhiều bài nên gây nhiễu cho phân cụm
BOILERPLATE = [
    r"(liên hệ|lh|ib|inbox|nhắn tin|gọi|call|zalo)\s*(ngay|trực tiếp|qua)?\s*(zalo|sđt|sdt|số điện thoại)?\s*[:.]?",
    r"(địa chỉ|đc|đ/c)\s*[:.][^\n]*",
    r"(bao test|bảo hành|ship cod|giao hàng|freeship|miễn phí ship)( toàn quốc)?",
]


# Đưa các cách viết đơn vị đo về một dạng
UNITS = {"ki lô gam": "kg", "kilogram": "kg", "kg": "kg", "gram": "g", "gr": "g", "g": "g",
         "mililit": "ml", "ml": "ml", "lít": "l", "lit": "l", "l": "l", "centimet": "cm", "cm": "cm",
         "mm": "mm", "inches": "inch", "inch": "inch", "watt": "w", "w": "w", "gb": "gb", "mah": "mah"}
UNIT_PATTERN = r"(\d+(?:[.,]\d+)?)\s*(" + "|".join(sorted(UNITS, key=len, reverse=True)) + r")(?!\w)"


def normalize_units(text):
    return re.sub(UNIT_PATTERN, lambda m: m.group(1).replace(",", ".") + UNITS[m.group(2)], text)


def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", html.unescape(text))
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.lower()
    for pattern in BOILERPLATE:
        text = re.sub(pattern, " ", text, flags=re.DOTALL)
    text = re.sub(r"https?://\S+|www\.\S+|\S+@\S+\.\w+", " ", text)   # link, email
    text = re.sub(r"(?<!\d)(\+84|0)\d{9}(?!\d)", " ", text)           # số điện thoại
    text = re.sub(r"[^\w\s.,%/+\-]", " ", text)                       # icon, ký tự lạ
    text = normalize_units(text)
    return re.sub(r"\s+", " ", text).strip()


def build_text(name, description):
    """Đầu vào của bài toán: tiêu đề + mô tả (KHÔNG ghép danh mục để tránh lộ nhãn)"""
    return clean_text(f"{name if isinstance(name, str) else ''}. {description if isinstance(description, str) else ''}")
