"""End-to-end checks of the real Python HTTP handler on a temporary local port."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from io import BytesIO
from threading import Thread

import pandas as pd
import pytest

from app.app import make_handler
from app.frozen_index import EVALUATION, TOPICS, FrozenTrainIndex
from app.views import CatalogViews


@pytest.fixture(scope="module")
def fetch():
    view = CatalogViews(FrozenTrainIndex(), TOPICS, EVALUATION)
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(view))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def request(path, status=200):
        conn = HTTPConnection("127.0.0.1", server.server_port, timeout=15)
        try:
            conn.request("GET", path)
            res = conn.getresponse()
            payload = res.read()
            assert res.status == status, path
            return payload
        finally:
            conn.close()

    try:
        yield request
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_all_read_only_pages_and_assets(fetch):
    for path in (
        "/",
        "/catalog",
        "/saved",
        "/search",
        "/quality",
        "/methodology",
        "/evaluation?unit=rate&k=6",
        "/retrieval-evaluation",
        "/captions",
        "/cluster?c=4",
        "/product?id=ct136340760",
        "/diagnostics?experiment=T6&k=9",
    ):
        assert b"<h1>" in fetch(path)
    for asset in ("styles.css", "analysis.css", "app.js", "map.js", "charts.js", "fonts.css"):
        assert fetch("/static/" + asset)
    assert b"ct136340760" in fetch("/suggest?q=ct136340760")
    assert fetch("/eda-image?name=word_frequency").startswith(b"\x89PNG")
    assert not fetch("/favicon.ico", 204)
    for c in range(6):
        assert (
            fetch(f"/wordcloud?c={c}")
            == (TOPICS / "wordclouds" / f"cluster_{c}_wordcloud.png").read_bytes()
        )


def test_seed_export_and_topic_provenance(fetch):
    def csv(key):
        return pd.read_csv(BytesIO(fetch("/download?f=" + key)))

    grid = csv("seed0")
    assert len(grid) == 81 and grid.seed.eq(0).all() and grid.split.eq("dev").all()
    assert grid.groupby("k").experiment_id.nunique().eq(9).all()
    assert len(csv("title-captions")) == 6
    assert "Cụm 4 - máy" in csv("captions").caption.tolist()
    assert len(csv("experiments")) == 81 and len(csv("best")) == 9
    assert len(csv("keywords")) > 0


def test_bad_inputs_are_handled(fetch):
    for path in (
        "/cluster?c=-1",
        "/diagnostics?k=11",
        "/diagnostics?experiment=T0",
        "/diagnostics?id=ct136340760",
        "/evaluation?k=foo",
        "/wordcloud?c=6",
    ):
        assert b"<h1>" in fetch(path, 400)
    for path in ("/unknown", "/download?f=unknown", "/eda-image?name=unknown"):
        assert b"<h1>" in fetch(path, 404)
