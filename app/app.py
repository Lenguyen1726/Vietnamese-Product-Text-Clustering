"""Read-only local Python web app. Run: python app/app.py."""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dev_data import APP_DATA
from app.frozen_index import EVALUATION, TOPICS, FrozenTrainIndex
from app.presenters import layout, notice
from app.views import CatalogViews

STATIC = ROOT / "app/static"


def make_handler(views):
    """Only allow known display routes, known assets and explicitly safe aggregate CSVs."""
    download_map = {
        "experiments": views.evaluation_dir / "experiment_comparison.csv",
        "best": views.evaluation_dir / "best_configuration_by_algorithm_vectorization.csv",
        "cluster-sizes": views.evaluation_dir / "selected_cluster_sizes.csv",
        "retrieval": views.evaluation_dir / "retrieval_dev_smoke.csv",
        "keywords": views.topics_dir / "keywords.csv",
        "title-captions": APP_DATA / "captions_title.csv",
        "captions": views.topics_dir / "captions.csv",
    }

    assets = {
        "/static/" + name: (STATIC / name, mime)
        for name, mime in (
            ("styles.css", "text/css"),
            ("analysis.css", "text/css"),
            ("fonts.css", "text/css"),
            ("map.js", "text/javascript"),
            ("app.js", "text/javascript"),
            ("charts.js", "text/javascript"),
        )
    }
    for path in (STATIC / "fonts").glob("be-vietnam-pro-*.woff2"):
        assets["/static/fonts/" + path.name] = (path, "font/woff2")

    home = views.overview()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            args = parse_qs(url.query, keep_blank_values=True)

            def get(key, default="", limit=200):
                return args.get(key, [default])[0][:limit]

            try:
                if url.path == "/":
                    body = home
                elif url.path == "/saved":
                    body = views.saved(get("ids", limit=3000))
                elif url.path == "/suggest":
                    query = get("q").strip()
                    results = views.suggest(query) if query else []
                    self.respond(
                        json.dumps(results, ensure_ascii=False).encode("utf-8"), "application/json"
                    )
                    return
                elif url.path == "/catalog":
                    body = views.catalog_page(
                        get("q"),
                        get("cluster"),
                        get("category"),
                        get("sort", "name"),
                        int(get("page", "1")),
                    )
                elif url.path == "/cluster":
                    c = int(get("c"))
                    if c not in range(views.index.k):
                        raise ValueError("Không tìm thấy cụm.")
                    body = views.cluster(
                        c, get("q"), int(get("page", "1")), int(get("sample", "0")) % 10000
                    )
                elif url.path == "/product":
                    body = views.product_detail(get("id", limit=100))
                elif url.path == "/search":
                    body = views.search(
                        get("id", limit=100).strip(),
                        get("text", limit=2000),
                        get("mode", "compare"),
                        get("go") == "1",
                        get("title"),
                    )
                elif url.path == "/captions":
                    body = views.captions_view()
                elif url.path == "/quality":
                    body = views.data_quality()
                elif url.path == "/evaluation":
                    body = views.evaluation(
                        get("experiment"), int(get("k", str(views.index.k))), get("unit", "count")
                    )
                elif url.path == "/diagnostics":
                    body = views.diagnostics(
                        get("experiment"),
                        int(get("k", str(views.index.k))),
                        get("sort", "near"),
                        get("q", limit=160),
                        int(get("page", "1")),
                        get("id"),
                    )
                elif url.path == "/retrieval-evaluation":
                    body = views.retrieval_evaluation()
                elif url.path == "/methodology":
                    body = views.methodology()
                elif url.path in assets:
                    path, mime = assets[url.path]
                    self.respond(path.read_bytes(), mime, asset=True)
                    return
                elif url.path == "/eda-image":
                    name = get("name")
                    allowed = {
                        "category_distribution",
                        "description_length_distribution",
                        "title_length_distribution",
                        "missing_description",
                        "word_frequency",
                    }
                    if name not in allowed:
                        self.page_error("Không tìm thấy biểu đồ EDA.", 404)
                        return
                    self.respond(
                        (ROOT / "artifacts/eda" / (name + ".png")).read_bytes(), "image/png"
                    )
                    return
                elif url.path == "/wordcloud":
                    c = int(get("c"))
                    if c not in range(views.index.k):
                        raise ValueError("Không tìm thấy cụm.")
                    f = views.topics_dir / "wordclouds" / f"cluster_{c}_wordcloud.png"
                    if not f.is_file():
                        self.page_error("WordCloud chưa được sinh.", 404)
                        return
                    self.respond(f.read_bytes(), "image/png")
                    return
                elif url.path == "/download":
                    if get("f") == "seed0":
                        csv = views.dev.grid.reset_index().to_csv(index=False)
                        self.respond(
                            csv.encode("utf-8-sig"),
                            "text/csv; charset=utf-8",
                            attachment="dev_seed0.csv",
                        )
                        return
                    f = download_map.get(get("f"))
                    if f is None or not f.is_file():
                        self.page_error("Tệp kết quả không khả dụng.", 404)
                        return
                    key = get("f")
                    if key in {"experiments", "best"}:
                        frame = pd.read_csv(f)
                        col = "split"
                        if col not in frame.columns or not frame[col].eq("dev").all():
                            self.page_error(
                                "Tệp không phải kết quả Dev thuần túy; không xuất.", 403
                            )
                            return
                    self.respond(f.read_bytes(), "text/csv; charset=utf-8", attachment=f.name)
                    return
                elif url.path == "/favicon.ico":
                    self.send_response(204)
                    self.end_headers()
                    return
                else:
                    self.page_error("Không tìm thấy trang.", 404)
                    return
                self.respond(body.encode("utf-8"), "text/html; charset=utf-8")
            except (ValueError, KeyError) as exc:
                self.page_error(str(exc), 400)
            except OSError:
                self.page_error("Tệp kết quả không khả dụng. Kiểm tra README và artifacts.", 503)

        def page_error(self, message, status):
            body = layout(
                "Thông báo",
                "<h1>Không thể mở nội dung</h1>"
                + notice(message)
                + '<a class="button secondary" href="/">Về tổng quan</a>',
            )
            self.respond(body.encode("utf-8"), "text/html; charset=utf-8", status)

        def respond(self, body, content_type, status=200, attachment=None, asset=False):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'self'; connect-src 'self'; font-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self'; form-action 'self'; base-uri 'none'; frame-ancestors 'none'",
            )
            self.send_header("Cache-Control", "private, max-age=3600" if asset else "no-store")
            if attachment:
                self.send_header("Content-Disposition", f'attachment; filename="{attachment}"')
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass  # Browser cancelled a previous autocomplete request.

        def log_message(self, format, *args):
            # Do not log query contents or identifiers.
            return

    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--open", action="store_true", help="Mở trình duyệt mặc định sau khi khởi động")
    p.add_argument("--port", type=int, default=8501)
    p.add_argument("--config", type=Path, default=EVALUATION / "selected_configuration.json")
    p.add_argument("--topics", type=Path, default=TOPICS)
    a = p.parse_args()
    try:
        if a.config.name != "selected_configuration.json":
            p.error("Hãy chọn selected_configuration.json cùng thư mục với các kết quả Dev.")
        index = FrozenTrainIndex(a.config.parent)
        views = CatalogViews(index, a.topics, a.config.parent)
        server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(views))
    except FileNotFoundError as exc:
        p.error(
            f"Thiếu {exc.filename}. Kiểm tra tài liệu docs/APP_GUIDE.md và bộ dữ liệu CORE-VERIFIED."
        )
    except (ValueError, KeyError) as exc:
        p.error(f"Dữ liệu không đồng nhất. {exc}")
    except OSError as exc:
        p.error(f"Không mở được ứng dụng. {exc}. Nếu cổng đang bận, dùng --port 8502.")
    if a.open:
        webbrowser.open(f"http://127.0.0.1:{server.server_port}/")
    print(f"VietCluster · Mở http://127.0.0.1:{a.port} (local demo)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
