"""Download planning and legal fetching for the dataset toolkit.

Two kinds of plan items:
  UrlItem     — a file with a stable public URL (HOT3D clip tars on
                Hugging Face); fetched with retries, resume, temporary
                .part files, and integrity verification (size, and
                sha256 when known).
  ManualItem  — a source that legally requires a human step
                (registration, license click-through, web forms). The
                toolkit prints the official entry point and instructions
                and never automates or proxies the acquisition.

Version pinning: HOT3D downloads resolve against a pinned repository
revision (HF_REVISION) — the commit whose published file sha256 values
the frozen manifest was verified against. There is no fallback to another
revision: if the host ever removes the pinned commit, the fetch fails
with an explicit error (re-pin only after verifying the new files'
digests). The per-file
sha256 checks against the hub-published values are the integrity anchor.

No credentials are stored or embedded. If a host starts requiring
authentication, the environment token is passed through verbatim
(HF_TOKEN for Hugging Face) — users provide their own. The token goes to
the Hugging Face origin only: a download URL answers with a redirect to
the hub's storage, and that request — and any other request to another
origin — is made without the credential. Tokens never appear in errors,
logs or reports.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

USER_AGENT = "egohoir-dataset-toolkit/1.0 (+benchmark data preparation)"
CHUNK = 1 << 20
RETRIES = 3
RETRY_BACKOFF_SECONDS = 5.0

HF_REPO = "bop-benchmark/hot3d"
HF_REVISION = "30fe9674782f32e1e5edba98476b6ff4300132c5"

# The only origin that may receive a user's token: the Hugging Face hub itself.
CREDENTIAL_ORIGINS = frozenset({("https", "huggingface.co")})


def _origin(url: str) -> tuple[str, str]:
    scheme, netloc = urllib.parse.urlsplit(url)[:2]
    return (scheme.lower(), netloc.lower())


def _bearer(url: str, token: str | None) -> dict[str, str]:
    """The Authorization header for a request to ``url``: empty unless ``url`` is the hub's origin."""
    if token and _origin(url) in CREDENTIAL_ORIGINS:
        return {"Authorization": f"Bearer {token}"}
    return {}


class _CredentialScopeRedirect(urllib.request.HTTPRedirectHandler):
    """Follows redirects, but never carries a credential to another origin.

    urllib re-sends the request's headers on every redirect, Authorization
    included. A redirect that leaves the origin of the request it answers
    is followed without it.
    """

    def redirect_request(self, req, fp, code, msg, headers, newurl, *args, **kwargs):
        new = super().redirect_request(req, fp, code, msg, headers, newurl, *args, **kwargs)
        if new is not None and _origin(new.full_url) != _origin(req.full_url):
            new.headers.pop("Authorization", None)
        return new


_OPENER = urllib.request.build_opener(_CredentialScopeRedirect())


def _open(request: urllib.request.Request, timeout: float):
    return _OPENER.open(request, timeout=timeout)


@dataclass
class UrlItem:
    key: str
    adapter: str
    url: str
    dest: Path
    ref_url: str = ""            # human-browsable reference page
    size: int | None = None      # bytes, when known (metadata probe)
    sha256: str | None = None    # when published by the host
    status: str = "pending"      # pending | cached | cached_unverified |
                                 # downloaded | failed
    error: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return "url"


@dataclass
class ManualItem:
    key: str
    adapter: str
    instructions: str
    status: str = "access_required"
    notes: list[str] = field(default_factory=list)

    @property
    def kind(self) -> str:
        return "manual"


DownloadItem = UrlItem | ManualItem


class DownloadError(RuntimeError):
    pass


class StorageError(DownloadError):
    """The local disk refused a write (full, over quota, not writable). Not a
    network problem: retrying, or moving on to the next file, cannot help."""


def _storage_error(path: Path, error: OSError) -> StorageError:
    reason = error.strerror or str(error)
    return StorageError(
        f"cannot write {path.name}: {reason}. The local disk is full, over "
        "quota, or not writable — free space and re-run the same command "
        "(finished downloads are kept, the interrupted file resumes)")


def _open_to_write(path: Path, mode: str):
    try:
        return path.open(mode)
    except OSError as error:
        raise _storage_error(path, error) from error


def hf_resolve_url(repo: str, path: str, revision: str = HF_REVISION) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def _sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def hf_paths_info(repo: str, paths: list[str], token: str | None = None,
                  timeout: float = 30.0,
                  revision: str = HF_REVISION) -> dict[str, dict]:
    """Ask the Hugging Face hub for {size, lfs.sha256} of specific files.

    One POST for the whole batch against the pinned revision. No silent
    fallback: metadata, download URLs, sizes, and hashes must all refer
    to the SAME revision — if the pinned revision is gone we fail
    loudly instead of mixing versions.
    """
    url = f"https://huggingface.co/api/datasets/{repo}/paths-info/{revision}"
    body = json.dumps({"paths": paths}).encode("utf-8")
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT, **_bearer(url, token)}
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _open(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        if error.code == 404 and revision != "main":
            raise DownloadError(
                f"pinned revision {revision} is no longer available on {repo}; "
                "refusing to fall back to a different revision — re-pin "
                "after verifying the new files' digests") from error
        raise DownloadError(f"HF paths-info HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, ValueError) as error:
        raise DownloadError(f"HF paths-info unavailable: {error}") from error
    info: dict[str, dict] = {}
    for entry in payload:
        name = entry.get("path", "")
        lfs = entry.get("lfs") or {}
        info[name] = {"size": entry.get("size"), "sha256": lfs.get("oid")}
    return info


def _head_size(url: str, token: str | None = None) -> int | None:
    """Best-effort size probe via HEAD (Content-Length)."""
    headers = {"User-Agent": USER_AGENT, **_bearer(url, token)}
    request = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with _open(request, timeout=30) as response:
            length = response.headers.get("Content-Length")
            return int(length) if length else None
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def fetch_with_resume(url: str, dest: Path, *, expected_size: int | None = None,
                      sha256: str | None = None, token: str | None = None,
                      retries: int = RETRIES) -> None:
    """Download url to dest with Range resume, retries, and verification.

    Writes to dest.with_suffix(dest.suffix + '.part') and renames only
    after all checks pass, so interrupted downloads never leave a file
    that looks complete. Resume edge cases handled explicitly: a .part
    that already reached the expected size is verified in place (hash
    mismatch => discarded, not resumed from a wrong offset); a .part
    LARGER than the expected file, a server that ignores Range, and the
    416 status are all treated as "stale offset" and restart from zero.
    """
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise _storage_error(dest.parent, error) from error
    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": USER_AGENT, **_bearer(url, token)}

    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            if dest.is_file():
                # A finalized file from an earlier run: verify, keep or discard.
                size_ok = (expected_size is None
                           or dest.stat().st_size == expected_size)
                hash_ok = (sha256 is None or _sha256_of(dest) == sha256)
                if size_ok and hash_ok:
                    return
                dest.unlink()
            have = part.stat().st_size if part.exists() else 0
            if expected_size is not None and have >= expected_size:
                # part claims to be complete (or overlong): verify or restart
                if have == expected_size:
                    try:
                        _verify_and_finalize(part, dest, expected_size, sha256)
                        return
                    except DownloadError:
                        part.unlink()   # wrong content: never resume it
                        have = 0
                else:
                    part.unlink()       # longer than the file: stale offset
                    have = 0
            request_headers = dict(headers)
            if have:
                request_headers["Range"] = f"bytes={have}-"
            request = urllib.request.Request(url, headers=request_headers)
            with _open(request, timeout=60) as response:
                if have and response.status == 206:
                    mode = "ab"
                elif have:
                    # server ignored the range: restart from scratch
                    mode, have = "wb", 0
                else:
                    mode = "wb"
                content_length = response.headers.get("Content-Length")
                total = have + int(content_length) if content_length else None
                handle = _open_to_write(part, mode)
                try:
                    downloaded = have
                    while True:
                        block = response.read(CHUNK)   # network errors keep their meaning
                        if not block:
                            break
                        try:
                            handle.write(block)
                        except OSError as error:   # full disk, quota, I/O error
                            raise _storage_error(part, error) from error
                        downloaded += len(block)
                finally:
                    try:
                        handle.close()
                    except OSError as error:
                        raise _storage_error(part, error) from error
                if total is not None and downloaded != total:
                    raise DownloadError(
                        f"short read: {downloaded} of {total} bytes for {url}")
            _verify_and_finalize(part, dest, expected_size, sha256)
            return
        except StorageError:
            raise                          # the disk, not the network: no retry
        except urllib.error.HTTPError as error:
            last_error = error
            if error.code == 416 and part.exists():
                part.unlink()  # range no longer satisfiable: stale offset
            if attempt < retries:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
        except (urllib.error.URLError, TimeoutError, ConnectionError,
                DownloadError) as error:
            last_error = error
            if isinstance(error, DownloadError) and part.exists() \
                    and part.stat().st_size == (expected_size or -1):
                part.unlink()  # complete-but-wrong content: restart next try
            if attempt < retries:
                time.sleep(RETRY_BACKOFF_SECONDS * attempt)
    raise DownloadError(f"download failed after {retries} attempts: {url}: {last_error}")


def _verify_and_finalize(part: Path, dest: Path, expected_size: int | None,
                         sha256: str | None) -> None:
    actual_size = part.stat().st_size
    if expected_size is not None and actual_size != expected_size:
        raise DownloadError(
            f"size mismatch for {dest.name}: got {actual_size}, "
            f"expected {expected_size}")
    if sha256 is not None:
        actual = _sha256_of(part)
        if actual != sha256:
            raise DownloadError(
                f"sha256 mismatch for {dest.name}: got {actual}, "
                f"expected {sha256}")
    shutil.move(str(part), str(dest))


def refresh_hf_metadata(items: list[UrlItem], repo: str,
                        token: str | None = None) -> bool:
    """Fill size/sha256 on UrlItems from the HF paths-info API.

    The LFS oid IS the file sha256, so every downloaded tar is verified
    against the value the hub published — no trust in the transport.
    Returns False when metadata could not be obtained (callers must not
    then treat an existing cache as verified).
    """
    by_path = {f"train_aria/{item.dest.name}": item for item in items
               if item.dest.parent.name == "train_aria"}
    if not by_path:
        return True
    try:
        info = hf_paths_info(repo, sorted(by_path), token=token)
    except DownloadError as error:
        for item in by_path.values():
            item.notes.append(f"metadata unavailable ({error}); cache/download "
                              "cannot be hash-verified this run")
        return False
    for path, meta in info.items():
        item = by_path.get(path)
        if item is None:
            continue
        item.size = meta.get("size")
        item.sha256 = meta.get("sha256")
    return True


def cache_state(item: UrlItem) -> str:
    """Classify a local file against whatever integrity basis exists.

    "missing"      — no local file
    "verified"     — a known digest/size that the file actually matches
    "corrupt"      — a known digest/size that the file VIOLATES
    "unknown"      — local file present but no verification basis this run
    """
    if not item.dest.is_file():
        return "missing"
    if item.sha256 is None and item.size is None:
        return "unknown"
    if item.size is not None and item.dest.stat().st_size != item.size:
        return "corrupt"
    if item.sha256 is not None and _sha256_of(item.dest) != item.sha256:
        return "corrupt"
    return "verified"


def item_is_cached(item: UrlItem) -> bool:
    """True only for the verified state — never for corrupt or unknown."""
    return cache_state(item) == "verified"


def execute_plan(items: list[DownloadItem], *, token: str | None = None,
                 hf_repo: str = HF_REPO,
                 skip_manual: bool = True, log=print) -> list[DownloadItem]:
    """Run a download plan; manual items pass through untouched.

    Cache policy: a file counts as cached only when its integrity could be
    checked (published sha256 and/or size). When metadata is
    unavailable an existing local file is kept but reported
    `cached_unverified` — never claimed verified. A failed item marks
    itself failed and the plan continues (partial datasets are a
    reported outcome, never a crash). A storage error (full disk) is the
    exception: the plan stops there and the files not reached are
    reported failed as well, since none of them could be written.

    One progress line is logged per file that is fetched, and one
    summary line at the end.
    """
    url_items = [item for item in items if isinstance(item, UrlItem)]
    metadata_ok = refresh_hf_metadata(url_items, hf_repo, token=token)
    position = 0
    for index, item in enumerate(items):
        if isinstance(item, ManualItem):
            continue
        position += 1
        if item.size is None and item.sha256 is None and metadata_ok:
            # metadata obtained but this file missing from it: probe size
            item.size = _head_size(item.url, token=token)
        state = cache_state(item)
        if state == "verified":
            item.status = "cached"
            continue
        if state == "corrupt":
            # known-bad file: quarantine it, never use it again this run
            quarantine = item.dest.with_name(item.dest.name + ".corrupt")
            shutil.move(str(item.dest), str(quarantine))
            item.notes.append(f"known-corrupt cache quarantined at "
                              f"{quarantine.name}; re-downloading")
            log(f"[download] WARNING {item.key}: corrupt cache quarantined")
        elif state == "unknown":
            if item.dest.is_file():
                item.status = "cached_unverified"
                item.notes.append("kept local file WITHOUT verification "
                                  "(no size/sha256 basis available this run)")
                log(f"[download] WARNING {item.key}: cache present but "
                    "unverifiable")
                continue
        size = f" ({item.size / 1e6:.1f} MB)" if item.size else ""
        log(f"[download] {position}/{len(url_items)} {item.key}: "
            f"downloading{size}")
        try:
            fetch_with_resume(item.url, item.dest, expected_size=item.size,
                              sha256=item.sha256, token=token)
            item.status = "downloaded"
            if item.size is None and item.sha256 is None:
                item.notes.append("downloaded without integrity metadata "
                                  "(host metadata unavailable)")
        except StorageError as error:
            item.status = "failed"
            item.error = str(error)
            log(f"[download] STOPPED at {item.key}: {error}")
            for later in items[index + 1:]:
                if isinstance(later, UrlItem) and later.status == "pending":
                    later.status = "failed"
                    later.error = ("not attempted — the download stopped "
                                   "after a storage error")
            break
        except DownloadError as error:
            item.status = "failed"
            item.error = str(error)
            log(f"[download] FAILED {item.key}: {error}")
    counted = Counter(item.status for item in url_items)
    log(f"[download] {len(url_items)} files: {counted['downloaded']} downloaded, "
        f"{counted['cached']} already in the cache, "
        f"{counted['cached_unverified']} kept unverified, {counted['failed']} failed")
    return items


def env_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_TOKEN")
