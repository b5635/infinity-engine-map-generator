"""Find Infinity Engine games on this computer.

Looks at GOG and Steam's own records first, then a few folders where people
usually keep games. It never scans whole drives.
"""
from __future__ import annotations

import logging
import re
import string
import sys
from pathlib import Path

from .game import GameInstall, _find_child

log = logging.getLogger("immg.infinity.detect")

NAMES = {
    "pst": "Planescape: Torment", "bg1": "Baldur's Gate",
    "bg2": "Baldur's Gate II", "iwd": "Icewind Dale",
    "iwd2": "Icewind Dale II", "unknown": "Infinity Engine game",
}
_PARENTS = ("", "GOG Games", "Games", "Black Isle", "BeamDog Library",
            "Program Files (x86)", "Program Files",
            "Program Files (x86)/GOG Galaxy/Games",
            "Program Files (x86)/Black Isle",
            "Program Files (x86)/Steam/steamapps/common",
            "SteamLibrary/steamapps/common", "Steam/steamapps/common")


def _registry_paths() -> list[Path]:
    if sys.platform != "win32":
        return []
    import winreg

    found: list[Path] = []
    for root in (r"SOFTWARE\WOW6432Node\GOG.com\Games",
                 r"SOFTWARE\GOG.com\Games"):
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, root) as key:
                for i in range(winreg.QueryInfoKey(key)[0]):
                    try:
                        with winreg.OpenKey(key, winreg.EnumKey(key, i)) as sub:
                            found.append(Path(winreg.QueryValueEx(sub, "path")[0]))
                    except OSError:
                        continue
        except OSError:
            continue
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"SOFTWARE\Valve\Steam") as key:
            steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
        libraries = [steam]
        listing = steam / "steamapps" / "libraryfolders.vdf"
        if listing.is_file():
            text = listing.read_text(encoding="utf-8", errors="ignore")
            libraries += [Path(p.replace("\\\\", "\\"))
                          for p in re.findall(r'"path"\s+"([^"]+)"', text)]
        for library in libraries:
            common = library / "steamapps" / "common"
            if common.is_dir():
                found += [p for p in common.iterdir() if p.is_dir()]
    except OSError:
        pass
    return found


def _fixed_drives() -> list[Path]:
    if sys.platform != "win32":
        return []
    import ctypes

    return [Path(f"{letter}:/") for letter in string.ascii_uppercase
            if ctypes.windll.kernel32.GetDriveTypeW(f"{letter}:\\") == 3]


def _common_folders() -> list[Path]:
    found: list[Path] = []
    for drive in _fixed_drives():
        for parent in _PARENTS:
            folder = drive / parent if parent else drive
            try:
                found += [p for p in folder.iterdir() if p.is_dir()]
            except OSError:
                continue
    return found


def identify(folder: Path | str) -> GameInstall | None:
    """What game is in this folder? None if there is no game."""
    folder = Path(folder)
    for candidate in (folder, folder / "game"):
        try:
            names = {p.name.lower() for p in candidate.iterdir()}
        except OSError:
            continue
        if "chitin.key" in names:
            break
    else:
        return None
    label = str(candidate).lower()
    if "engine.lua" in names:
        try:
            text = _find_child(candidate, "engine.lua").read_text(
                encoding="utf-8", errors="ignore").lower()
        except (OSError, AttributeError):
            text = ""
        label = f"{text} {label}"
    if names & {"torment.exe", "torment64.exe"} or "torment" in label:
        game_id = "pst"
    elif "iwd2.exe" in names:
        game_id = "iwd2"
    elif names & {"idmain.exe", "icewind.exe", "icewind64.exe"} or \
            "icewind" in label:
        game_id = "iwd"
    elif "bgmain2.exe" in names or "siegeofdragonspear.exe" in names:
        game_id = "bg1"
    elif "bgmain.exe" in names or "gate ii" in label or "gate 2" in label:
        game_id = "bg2"
    elif "baldur" in label or "baldur.exe" in names:
        game_id = "bg1"
    else:
        game_id = "unknown"
    enhanced = "engine.lua" in names
    name = NAMES[game_id] + (" (Enhanced Edition)" if enhanced else "")
    return GameInstall(candidate, game_id, name)


def find_games(extra: list[str] | None = None) -> list[GameInstall]:
    seen: set[str] = set()
    games: list[GameInstall] = []
    for folder in [Path(p) for p in (extra or [])] + _registry_paths() \
            + _common_folders():
        game = identify(folder)
        if game is None:
            continue
        key = str(game.path.resolve()).lower()
        if key not in seen:
            seen.add(key)
            games.append(game)
    log.info("Found %d Infinity Engine game folder(s)", len(games))
    return games
