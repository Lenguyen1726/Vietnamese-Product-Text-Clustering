# Thu thập bài đăng sản phẩm tiếng Việt từ API công khai của Chợ Tốt (chotot.com)
# Đa luồng, dùng lại kết nối, thử lại khi lỗi, lưu checkpoint để chạy tiếp
import html
import json
import re
import threading
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date

import pandas as pd
import requests

from src import config

LIST_URL = "https://gateway.chotot.com/v1/public/ad-listing"
DETAIL_URL = "https://gateway.chotot.com/v1/public/ad-listing/{}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36",
    "Accept": "application/json",
    "Accept-Language": "vi-VN,vi;q=0.9",
}
PAGE = 50  # số bài mỗi trang (càng lớn càng ít request)
local = threading.local()


def session():
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers.update(HEADERS)
    return local.s


def _get(url, params=None, retries=3):
    for i in range(retries):
        try:
            time.sleep(random.uniform(0.05, 0.15))
            res = session().get(url, params=params, timeout=20)
            if res.status_code == 200:
                return res.json()
            if res.status_code == 404:
                return None
            print(f"  HTTP {res.status_code} | {res.text[:120]!r}")
        except (requests.RequestException, ValueError) as e:
            print(f"  Lỗi {type(e).__name__}, thử lại...")
        time.sleep(1 + i)
    return None


def html_to_text(raw):
    if not raw:
        return ""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", str(raw))
    text = re.sub(r"(?i)<br\s*/?>|</(p|div|li|h\d|tr)>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t\xa0]+", " ", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def load_checkpoint():
    rows = {}
    if config.CHECKPOINT.exists():
        for line in config.CHECKPOINT.read_text(encoding="utf-8").split("\n"):
            try:
                row = json.loads(line)
                rows[row["listing_id"]] = row
            except (ValueError, KeyError):
                pass  # dòng ghi dở khi bị tắt giữa chừng
    return rows


def parse_ad(ad, group):
    params = [f"{p.get('label', p.get('id', ''))}: {p.get('value', '')}" for p in ad.get("params") or [] if p.get("value")]
    lid = str(ad.get("list_id") or ad.get("ad_id") or "")
    return {
        "listing_id": "ct" + lid,  # mã bài dạng chuỗi, thống nhất cho cả nhóm
        "product_name": (ad.get("subject") or "").strip(),
        "description": html_to_text(ad.get("body")),
        "product_details": "\n".join(params),
        "category": ad.get("category_name") or group,
        "category_path": group,
        "category_group": group,
        "url": f"https://www.chotot.com/{lid}.htm",
        "collected_at": date.today().isoformat(),
    }


def list_ads(cg, limit):
    ads, seen = [], set()
    for page in range(0, 100):
        data = _get(LIST_URL, {"cg": cg, "limit": PAGE, "o": page * PAGE, "st": "s,k"})
        items = (data or {}).get("ads") or []
        new = [a for a in items if a.get("list_id") and a["list_id"] not in seen]
        if not new:
            break
        for a in new:
            seen.add(a["list_id"])
        ads += new
        if len(ads) >= limit:
            break
    return ads[:limit]


def fetch_one(ad, group):
    """Danh sách thường đã có body; nếu thiếu thì gọi trang chi tiết"""
    if len((ad.get("body") or "").split()) < 20:
        detail = _get(DETAIL_URL.format(ad["list_id"]))
        if detail and detail.get("ad"):
            ad = {**ad, **detail["ad"], "params": detail["ad"].get("parameters") or ad.get("params")}
    return parse_ad(ad, group) if ad.get("subject") else None


def _check_one(cat):
    cg, group = cat
    ads = list_ads(cg, 1)
    return cg, group, fetch_one(ads[0], group) if ads else None


def check_source():
    ok = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for cg, group, row in pool.map(_check_one, config.CATEGORIES):
            if row:
                ok += 1
                print(f"OK   {group}: {row['product_name'][:60]} | mô tả {len(row['description'])} ký tự")
            else:
                print(f"LỖI  {group} (cg={cg})")
    return ok


def collect(target=1700, workers=8):
    """Cào đến khi có ít nhất target bài thô. Lọc để sau"""
    rows = load_checkpoint()
    print(f"Đã có sẵn {len(rows)} bài trong checkpoint")
    cats = config.CATEGORIES
    per_category = -(-int(target * 1.15) // len(cats))
    for round_ in range(3):
        if len(rows) >= target:
            break
        todo = []
        with ThreadPoolExecutor(max_workers=len(cats)) as pool:  # lấy danh sách các danh mục song song
            for (cg, group), ads in zip(cats, pool.map(lambda c: list_ads(c[0], per_category), cats)):
                print(f"{group}: {len(ads)} bài")
                todo += [(a, group) for a in ads if "ct" + str(a["list_id"]) not in rows]
        print(f"Vòng {round_ + 1}: xử lý {len(todo)} bài...")
        with open(config.CHECKPOINT, "a", encoding="utf-8") as ck, ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fetch_one, a, g) for a, g in todo]
            for i, f in enumerate(as_completed(futures), start=1):
                row = f.result()
                if row:
                    rows[row["listing_id"]] = row
                    ck.write(json.dumps(row, ensure_ascii=False) + "\n")
                if i % 200 == 0:
                    ck.flush()
                    print(f"  {i}/{len(todo)} | đã có {len(rows)}")
        if not todo:
            break
        per_category = int(per_category * 1.5)
    if not rows:
        raise RuntimeError("Không lấy được dữ liệu từ Chợ Tốt. Kiểm tra mạng hoặc mã danh mục (--check).")
    return pd.DataFrame(list(rows.values()))
