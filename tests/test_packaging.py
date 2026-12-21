"""The Docker image and the web page: what goes in, who runs it, what it loads."""

import importlib.util
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_the_page_loads_nothing_from_other_sites():
    page = (ROOT / "web" / "app" / "static" / "index.html").read_text(encoding="utf-8")
    assert "googleapis" not in page and "gstatic" not in page
    # Everything the page fetches by itself (link href, script src, CSS url()) is local.
    assert not re.findall(r"<(?:link|script)[^>]+(?:href|src)=\"https?://", page)
    fonts = re.findall(r"url\('(/static/fonts/[^']+)'\)", page)
    assert len(fonts) == 4
    for url in fonts:
        assert (ROOT / "web" / "app" / url.lstrip("/")).is_file()
    for licence in ("OFL-DM-Mono.txt", "OFL-Syne.txt"):
        assert (ROOT / "web" / "app" / "static" / "fonts" / licence).is_file()


def test_documents_and_local_settings_stay_out_of_the_image():
    rules = set((ROOT / ".dockerignore").read_text().split())
    for pattern in ("**/ragmind-data", "**/uploads", "**/page_cache", "web/app/~", "**/*.pdf",
                    "**/*.epub", "**/*.docx", "**/.env", "web/docker-compose.override.yml"):
        assert pattern in rules


def test_the_container_runs_as_an_ordinary_user():
    dockerfile = (ROOT / "web" / "Dockerfile").read_text()
    assert "useradd" in dockerfile and 'ENTRYPOINT ["python", "/app/start.py"]' in dockerfile


def launcher():
    spec = importlib.util.spec_from_file_location("start", ROOT / "web" / "app" / "start.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() != 0, reason="needs root to change owners")
def test_the_launcher_hands_an_old_data_volume_to_the_app_user(tmp_path):
    (tmp_path / "uploads").mkdir()
    (tmp_path / "uploads" / "book.pdf").write_bytes(b"%PDF")
    (tmp_path / "index.npz").write_bytes(b"x")
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("not part of the data folder")
    (tmp_path / "link").symlink_to(outside)
    start = launcher()
    assert start.hand_over(str(tmp_path), 12345, 12345) == 5      # folder, uploads, book, index, link
    owners = {(p.lstat().st_uid, p.lstat().st_gid) for p in [tmp_path, *tmp_path.rglob("*")]}
    assert owners == {(12345, 12345)}
    assert outside.stat().st_uid == 0                              # a link's target is left alone
    assert start.hand_over(str(tmp_path), 12345, 12345) == 0       # the next start changes nothing
