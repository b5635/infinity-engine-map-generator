"""Downloads from Hugging Face, with real progress, resume and cancel.

huggingface_hub throws away partial files, which hurts when a 5 GB download
breaks at 90%. So this fetches the files itself: into ``<name>.part``, carrying
on from whatever is already there, and renamed once the checksum is right.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..utils.errors import UserFacingError

log = logging.getLogger("immg.model.downloader")

SPARE_BYTES = 1024 ** 3      # leave Windows some room
CHUNK = 1024 * 1024
RETRIES = 5                  # in a row, without receiving anything


@dataclass
class RepoFile:
    path: str
    size: int = 0
    sha256: str = ""         # only large files have one


@dataclass
class RepoJob:
    """Files from one repository, saved below ``subdir``."""
    repo_id: str
    revision: str | None
    files: list[RepoFile] = field(default_factory=list)
    subdir: str = ""


# (bytes done, bytes in total, name of the current file)
ProgressCallback = Callable[[int, int, str], None]


class DownloadCancelled(Exception):
    pass


def friendly_error(exc: Exception, repo_id: str, name: str = ""
                   ) -> UserFacingError:
    """Say what went wrong and what to do about it."""
    kind, text = type(exc).__name__, str(exc).lower()
    what = name or repo_id
    page = f"https://huggingface.co/{repo_id}"
    if kind == "GatedRepoError" or "gated" in text:
        return UserFacingError(
            "You need to accept the license first",
            f"{repo_id} is only open to people who accepted its license.",
            f"Open {page}, accept the license, then sign in at the bottom of "
            "the Models tab.")
    if "401" in text or "403" in text or kind == "RepositoryNotFoundError":
        return UserFacingError(
            "Hugging Face said no",
            f"{repo_id} is private, was removed, or your token has no access.",
            f"Check that {page} opens in your browser. If it needs an "
            "account, sign in at the bottom of the Models tab.")
    if isinstance(exc, FileNotFoundError) or "404" in text \
            or kind == "EntryNotFoundError":
        return UserFacingError(
            "File not found", f"{what} is not on Hugging Face anymore.",
            "Try another size, or check config/model.json.")
    if isinstance(exc, PermissionError):
        return UserFacingError(
            "Can't write to the model folder", str(exc),
            "Pick another folder on the Models tab.")
    if isinstance(exc, OSError) and (getattr(exc, "winerror", 0) == 112
                                     or "no space" in text):
        return UserFacingError(
            "The disk is full", f"There was no room left for {what}.",
            "Free up some space and press download again. It carries on "
            "where it stopped.")
    return UserFacingError(
        "The download stopped", f"{what}: {str(exc)[:300] or kind}",
        "Check your internet connection and press download again. It carries "
        "on where it stopped.")


def list_files(repo_id: str, token: str | None) -> dict[str, RepoFile]:
    from huggingface_hub import HfApi

    try:
        found = {}
        for item in HfApi().list_repo_tree(repo_id, recursive=True,
                                           token=token):
            if getattr(item, "size", None) is not None:
                found[item.path] = RepoFile(
                    item.path, item.size,
                    getattr(item.lfs, "sha256", "") if item.lfs else "")
        return found
    except Exception as exc:
        raise friendly_error(exc, repo_id) from exc


def download_jobs(jobs: list[RepoJob], dest_root: Path, token: str | None,
                  progress_cb: ProgressCallback | None = None,
                  should_cancel: Callable[[], bool] | None = None
                  ) -> list[Path]:
    """Download everything, skipping files that are already complete."""
    root = Path(dest_root)
    cancelled = should_cancel or (lambda: False)
    report = progress_cb or (lambda *_a: None)
    todo = [(job, f, root / job.subdir / f.path)
            for job in jobs for f in job.files]
    total = sum(f.size for _job, f, _target in todo)
    left = sum(f.size - _partial_size(target)
               for _job, f, target in todo if not _complete(target, f))
    _check_space(root, left)

    done, paths = 0, []
    for job, file, target in todo:
        if cancelled():
            raise DownloadCancelled()
        if not _complete(target, file):
            log.info("Downloading %s from %s", file.path, job.repo_id)
            try:
                _fetch(job, file, target, token, cancelled,
                       lambda n, base=done, name=file.path:
                           report(base + n, total, name))
            except (DownloadCancelled, UserFacingError):
                raise
            except Exception as exc:
                log.exception("Download of %s failed", file.path)
                raise friendly_error(exc, job.repo_id, file.path) from exc
        done += file.size
        report(done, total, file.path)
        paths.append(target)
    return paths


def _part(target: Path) -> Path:
    return target.with_name(target.name + ".part")


def _partial_size(target: Path) -> int:
    part = _part(target)
    return part.stat().st_size if part.is_file() else 0


def _fetch(job: RepoJob, file: RepoFile, target: Path, token: str | None,
           cancelled: Callable[[], bool], on_bytes: Callable[[int], None]
           ) -> None:
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(job.repo_id, file.path, revision=job.revision)
    headers = build_hf_headers(token=token) | {"Accept-Encoding": "identity"}
    part = _part(target)
    part.parent.mkdir(parents=True, exist_ok=True)
    if _partial_size(target) > file.size:
        part.unlink()

    failures = 0
    while True:
        have = _partial_size(target)
        if part.is_file() and have == file.size:
            break
        before = have
        try:
            resume = {"Range": f"bytes={have}-"} if have else {}
            with requests.get(url, headers=headers | resume, stream=True,
                              timeout=30) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    have = 0         # the server started over, so do we
                with part.open("ab" if have else "wb") as out:
                    on_bytes(have)
                    for chunk in response.iter_content(CHUNK):
                        if cancelled():
                            raise DownloadCancelled()
                        out.write(chunk)
                        have += len(chunk)
                        on_bytes(have)
        except (requests.ConnectionError, requests.Timeout,
                requests.exceptions.ChunkedEncodingError) as exc:
            failures = 1 if have > before else failures + 1
            if failures >= RETRIES:
                raise
            log.warning("Connection lost (%s), trying again", exc)
            for _ in range(failures * 4):
                if cancelled():
                    raise DownloadCancelled() from None
                time.sleep(0.5)
            continue
        if have != file.size:
            break

    if part.stat().st_size != file.size or not _checksum_ok(part, file):
        part.unlink()
        raise UserFacingError(
            "The download was damaged",
            f"{file.path} didn't arrive in one piece, so it was thrown away.",
            "Press download again.")
    part.replace(target)


def _checksum_ok(path: Path, file: RepoFile) -> bool:
    if not file.sha256:
        return True
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest() == file.sha256


def _complete(target: Path, file: RepoFile) -> bool:
    return target.is_file() and (
        not file.size or target.stat().st_size == file.size)


def _check_space(root: Path, needed: int) -> None:
    try:
        root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(root).free
    except OSError as exc:
        raise UserFacingError(
            "Can't use the model folder", f"{root}: {exc}",
            "Pick another folder on the Models tab.") from exc
    if needed and free < needed + SPARE_BYTES:
        raise UserFacingError(
            "Not enough disk space",
            f"This needs {needed / 1e9:.1f} GB and {root.anchor} has "
            f"{free / 1e9:.1f} GB free.",
            "Free up some space, or pick a folder on another drive.")


# -- Hugging Face account ------------------------------------------------------

def stored_token() -> str | None:
    """The token from an earlier sign-in, if there is one."""
    from huggingface_hub import get_token

    return get_token()


def sign_in(token: str) -> str:
    """Check a token, keep it in Hugging Face's own token file and return the
    account name."""
    from huggingface_hub import HfApi, login

    try:
        name = HfApi().whoami(token=token)["name"]
        login(token=token, add_to_git_credential=False)
    except Exception as exc:
        raise UserFacingError(
            "That token didn't work", "Hugging Face did not accept it.",
            "Make a new one with Read access at "
            "https://huggingface.co/settings/tokens and paste all of it.",
        ) from exc
    return name
