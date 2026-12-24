"""Downloads against a small local web server: resume, cancel, damage."""
from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import huggingface_hub
import pytest

from app.model import downloader as dl
from app.utils.errors import UserFacingError

DATA = bytes(range(256)) * 4096 * 4          # 4 MB
SHA = hashlib.sha256(DATA).hexdigest()


@pytest.fixture
def server(monkeypatch):
    class Handler(BaseHTTPRequestHandler):
        ranges, status, cut = [], 0, 0

        def do_GET(self):
            wanted = self.headers.get("Range")
            Handler.ranges.append(wanted)
            if Handler.status:
                self.send_error(Handler.status)
                return
            start = int(wanted[6:-1]) if wanted else 0
            self.send_response(206 if wanted else 200)
            self.send_header("Content-Length", str(len(DATA) - start))
            self.end_headers()
            stop = len(DATA)
            if Handler.cut:                     # drop the line once
                stop, Handler.cut = Handler.cut, 0
            self.wfile.write(DATA[start:stop])

        def log_message(self, *_args):
            pass

    web = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=web.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        huggingface_hub, "hf_hub_url", lambda *_a, **_k:
        f"http://127.0.0.1:{web.server_port}/file")
    monkeypatch.setattr(dl.time, "sleep", lambda _s: None)
    yield Handler
    web.shutdown()


def jobs(sha=SHA, size=len(DATA)):
    return [dl.RepoJob("a/b", None, [dl.RepoFile("x.bin", size, sha)], "sub")]


def test_download_and_skip_when_complete(tmp_path, server):
    seen = []
    paths = dl.download_jobs(jobs(), tmp_path, None,
                             lambda *e: seen.append(e))
    assert paths[0].read_bytes() == DATA
    assert seen[-1] == (len(DATA), len(DATA), "x.bin")
    assert [e[0] for e in seen] == sorted(e[0] for e in seen)
    dl.download_jobs(jobs(), tmp_path, None)
    assert len(server.ranges) == 1              # no second request


def test_cancel_midway_then_resume(tmp_path, server):
    got = []
    with pytest.raises(dl.DownloadCancelled):
        dl.download_jobs(jobs(), tmp_path, None,
                         lambda n, *_a: got.append(n),
                         lambda: bool(got) and got[-1] >= 1024 * 1024)
    part = tmp_path / "sub" / "x.bin.part"
    kept = part.stat().st_size
    assert 0 < kept < len(DATA)
    assert not (tmp_path / "sub" / "x.bin").exists()
    dl.download_jobs(jobs(), tmp_path, None)
    assert server.ranges[-1] == f"bytes={kept}-"
    assert (tmp_path / "sub" / "x.bin").read_bytes() == DATA
    assert not part.exists()


def test_dropped_connection_carries_on(tmp_path, server):
    server.cut = 1_500_000
    path = dl.download_jobs(jobs(), tmp_path, None)[0]
    assert path.read_bytes() == DATA
    assert len(server.ranges) == 2


def test_damaged_file_is_thrown_away(tmp_path, server):
    with pytest.raises(UserFacingError, match="damaged"):
        dl.download_jobs(jobs(sha="0" * 64), tmp_path, None)
    assert list((tmp_path / "sub").iterdir()) == []


@pytest.mark.parametrize("status, words", [
    (401, "said no"), (404, "not found"), (500, "stopped")])
def test_server_errors_say_what_to_do(tmp_path, server, status, words):
    server.status = status
    with pytest.raises(UserFacingError) as caught:
        dl.download_jobs(jobs(), tmp_path, None)
    assert words in caught.value.title.lower() and caught.value.hint


def test_full_disk_is_noticed_first(tmp_path, server):
    with pytest.raises(UserFacingError, match="disk space"):
        dl.download_jobs(jobs(size=10 ** 16), tmp_path, None)
    assert server.ranges == []


def test_gated_repo_points_to_the_license():
    error = dl.friendly_error(Exception("403: gated repo"), "a/b")
    assert "license" in error.title and "huggingface.co/a/b" in error.hint


def test_sign_in_reads_the_account_name(monkeypatch):
    monkeypatch.setattr(huggingface_hub.HfApi, "whoami",
                        lambda _self, token: {"name": "someone"})
    monkeypatch.setattr(huggingface_hub, "login", lambda **_k: None)
    assert dl.sign_in("hf_x") == "someone"
