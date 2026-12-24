"""Reading games, exporting areas, and editing walk maps and layouts."""
from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from app.infinity.area import load_search_map, render_area
from app.infinity.detect import identify
from app.infinity.export import export_area
from app.infinity.game import Game
from app.layout.plan import BRUSHES, BUILDING, GROUND, TEMPLATES, WATER, Layout
from app.utils.errors import UserFacingError
from app.walkmap.grid import WalkMap, grid_size, load_grid


def picture(width=640, height=512):
    y, x = np.mgrid[0:height, 0:width]
    return Image.fromarray(np.dstack(
        [x // 64 * 20, y // 64 * 25, (x + y) // 128 * 20]).astype(np.uint8))


# -- games -------------------------------------------------------------------

@pytest.mark.parametrize("files, expected", [
    (["torment.exe"], "pst"), (["bgmain2.exe"], "bg1"), (["bgmain.exe"], "bg2"),
    (["idmain.exe"], "iwd"), (["iwd2.exe"], "iwd2")])
def test_games_are_recognised(game_folder, files, expected):
    for name in files:
        (game_folder / name).touch()
    assert identify(game_folder).game_id == expected


def test_folder_without_a_game(tmp_path):
    assert identify(tmp_path) is None
    with pytest.raises(UserFacingError, match="chitin.key"):
        Game(tmp_path)


def test_exported_area_reads_back_the_same(tmp_path, game_folder):
    image = picture()
    grid = np.ones(grid_size(*image.size), np.uint8)
    grid[:10] = 0
    files = export_area(image, grid, "ar9500", tmp_path / "out")
    for path in files:
        if path.suffix != ".txt":
            path.replace(game_folder / "override" / path.name)
    game = Game(game_folder)
    assert game.areas() == ["AR9500"]
    assert (np.asarray(render_area(game, "AR9500")) == np.asarray(image)).all()
    back = load_search_map(game, "AR9500")
    assert (back[:grid.shape[0], :grid.shape[1]] == grid).all()


def test_export_refuses_to_write_into_a_game(game_folder):
    grid = np.ones(grid_size(640, 512), np.uint8)
    with pytest.raises(UserFacingError, match="game folder"):
        export_area(picture(), grid, "AR9500", game_folder / "override")
    assert list((game_folder / "override").iterdir()) == []


@pytest.mark.parametrize("name", ["", "AR95", "AREA95", "../AR9500"])
def test_export_checks_the_name(tmp_path, name):
    with pytest.raises(UserFacingError, match="name"):
        export_area(picture(), np.ones((43, 40), np.uint8), name, tmp_path)


def test_export_needs_walkable_ground(tmp_path):
    with pytest.raises(UserFacingError, match="walkable"):
        export_area(picture(), np.zeros((43, 40), np.uint8), "AR9500", tmp_path)


# -- walk maps ---------------------------------------------------------------

def test_original_brush_restores_only_where_painted():
    walk = WalkMap(np.ones((30, 40), np.uint8))
    walk.begin()
    walk.paint((10, 5), (10, 35), 5, 0)
    walk.end()
    walk.begin()
    walk.paint((10, 5), (10, 5), 5, None)
    walk.end()
    assert walk.grid[10, 5] == 1 and walk.grid[10, 30] == 0
    assert walk.undo() and walk.grid[10, 5] == 0
    assert walk.redo() and walk.grid[10, 5] == 1
    walk.revert()
    assert not walk.changed
    assert walk.undo() and walk.grid[10, 30] == 0


def test_clean_up_and_pockets():
    grid = np.zeros((40, 60), np.uint8)
    grid[10:35, 5:40] = 7
    grid[20, 20] = 0                    # speck
    grid[2:8, 48:56] = 7                # cut off
    walk = WalkMap(grid)
    assert walk.clean_up() and walk.grid[20, 20] == 7
    assert any("cut off" in p for p in walk.problems())
    assert walk.close_pockets() and walk.grid[5, 50] == 0


def test_walk_map_file_round_trip(tmp_path):
    grid = np.arange(16, dtype=np.uint8).reshape(2, 8).repeat(8, 0).repeat(5, 1)
    WalkMap(grid).save_bmp(tmp_path / "x.bmp")
    assert (load_grid(tmp_path / "x.bmp") == grid).all()
    with pytest.raises(ValueError, match="different picture"):
        load_grid(tmp_path / "x.bmp", (90, 90))


def test_guess_has_one_value_per_cell():
    from app.walkmap.guess import WEIGHTS, guess_walkable

    assert WEIGHTS.is_file()
    grid = guess_walkable(picture(700, 530))
    assert grid.shape == grid_size(700, 530)
    assert set(np.unique(grid)) <= {0, 1}


# -- layouts -----------------------------------------------------------------

def test_layout_gives_picture_legend_and_walk_map():
    plan = Layout(1024, 768, BUILDING)
    plan.begin()
    plan.rectangle((0, 384), (1024, 768), GROUND)
    plan.paint((800, 600), (900, 600), 100, WATER)
    assert plan.end()
    assert plan.to_image().size == (1024, 768)
    assert plan.to_image().getpixel((10, 10)) == BRUSHES[BUILDING].color
    assert "teal is water" in plan.note() and "green" not in plan.note()
    walk = plan.to_walk_grid()
    assert walk.shape == grid_size(1024, 768)
    assert (walk[5, 5], walk[60, 5], walk[50, 53]) == (0, 1, 12)
    assert plan.undo() and (plan.labels == BUILDING).all()


def test_layout_file_round_trip(tmp_path):
    for template in TEMPLATES:
        plan = Layout(1024, 768)
        plan.apply_template(template)
        plan.save(tmp_path / "l.png")
        assert (Layout.load(tmp_path / "l.png").labels == plan.labels).all()
        assert plan.to_walk_grid().any()


def test_fill_stops_at_edges():
    plan = Layout(512, 512, GROUND)
    plan.rectangle((200, 0), (220, 512), BUILDING)
    plan.fill((10, 10), WATER)
    assert plan.labels[5, 5] == WATER and plan.labels[5, 100] == GROUND


def test_opening_something_that_isnt_a_layout(tmp_path):
    (tmp_path / "x.png").write_text("no")
    with pytest.raises(UserFacingError, match="layout"):
        Layout.load(tmp_path / "x.png")
