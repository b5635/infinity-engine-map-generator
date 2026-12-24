"""Tests for the generation history store."""
from __future__ import annotations

from PIL import Image

from app.history.history import HistoryEntry, HistoryStore


def _image():
    return Image.new("RGB", (320, 240), color=(120, 90, 60))


def _meta(seed=5):
    return {"prompt": "a crypt", "seed": seed, "steps": 8,
            "guidance_scale": 1.0, "width": 320, "height": 240,
            "model_repo": "owner/model", "created": "2026-01-01T00:00:00"}


def test_add_entry_saves_image_and_thumbnail(tmp_path):
    out = tmp_path / "maps"
    store = HistoryStore(path=tmp_path / "history.json")
    entry = store.add(_image(), _meta(), {"steps": 8}, out, name_hint="crypt test")
    from pathlib import Path

    png = Path(entry.image_path)
    assert png.exists()
    assert png.suffix == ".png"
    assert "crypt test" in png.name
    assert entry.sidecar_path and Path(entry.sidecar_path).exists()
    assert entry.thumbnail_path and Path(entry.thumbnail_path).exists()
    assert entry.prompt == "a crypt"
    assert entry.seed == 5


def test_no_overwrite_on_same_name(tmp_path):
    out = tmp_path / "maps"
    store = HistoryStore(path=tmp_path / "history.json")
    e1 = store.add(_image(), _meta(), {}, out, name_hint="same")
    e2 = store.add(_image(), _meta(), {}, out, name_hint="same")
    assert e1.image_path != e2.image_path


def test_entries_newest_first_and_persisted(tmp_path):
    path = tmp_path / "history.json"
    store = HistoryStore(path=path)
    store.add(_image(), _meta(seed=1), {}, tmp_path)
    store.add(_image(), _meta(seed=2), {}, tmp_path)

    reloaded = HistoryStore(path=path)
    entries = reloaded.entries
    assert len(entries) == 2
    assert entries[0].seed == 2  # newest first
    assert entries[1].seed == 1


def test_remove_entry(tmp_path):
    store = HistoryStore(path=tmp_path / "history.json")
    entry = store.add(_image(), _meta(), {}, tmp_path)
    store.remove(entry.id)
    assert store.entries == []
    # File kept by default.
    from pathlib import Path

    assert Path(entry.image_path).exists()


def test_remove_with_file_deletion(tmp_path):
    store = HistoryStore(path=tmp_path / "history.json")
    entry = store.add(_image(), _meta(), {}, tmp_path)
    image_path = entry.image_path
    store.remove(entry.id, delete_file=True)
    from pathlib import Path

    assert not Path(image_path).exists()


def test_clear_keeps_files_by_default(tmp_path):
    store = HistoryStore(path=tmp_path / "history.json")
    entry = store.add(_image(), _meta(), {}, tmp_path)
    store.clear()
    assert store.entries == []
    from pathlib import Path

    assert Path(entry.image_path).exists()


def test_max_entries_trim(tmp_path):
    store = HistoryStore(path=tmp_path / "history.json", max_entries=3)
    for i in range(5):
        store.add(_image(), _meta(seed=i), {}, tmp_path)
    assert len(store.entries) == 3

def test_thumbnails_with_the_same_file_name_dont_collide(tmp_path):
    store = HistoryStore(path=tmp_path / "history.json")
    a = store.add(_image(), _meta(), {}, tmp_path / "a", name_hint="same")
    b = store.add(_image(), _meta(), {}, tmp_path / "b", name_hint="same")
    assert a.thumbnail_path != b.thumbnail_path
