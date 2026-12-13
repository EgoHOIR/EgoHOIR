"""FPHA adapter — official color frames of the First Person Hand Action
benchmark.

Source release `FPHA-annotations-v1_1`: the public FPHA distribution
(github.com/guiggh/hand_pose_action; access via the official request
form, academic-only, no redistribution). The evaluated stream is the
RealSense SR300 color stream (1920x1080, 30 Hz); `source_frame_ids` are
0-based indices into the take's color frames (contiguous from 0).

Two historical spellings of the slice ids exist (`fpha-s-1-...` and
`fpha-s_1-...`); the manifest's `source_sequence`
(`Subject_N/<action>/<take>`) is the authoritative mapping — never
re-derive it from the spelling.

Layout tolerance (the documented release layouts and the result of a
plain `unzip Subject_N.zip`):
  <root>/Video_files/Subject_N/<action>/<take>/color/color_XXXX.jpeg
  <root>/Subject_N/<action>/<take>/color/color_XXXX.jpeg
  <root>/Subject_N/<action>/<take>/color_XXXXXX.jpeg
and the same members inside `Subject_N.zip` archives (read in place —
no extraction required). Zero-padding (4 or 6) is detected per take.
"""
from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

from datasets.adapters.base import (
    ClipBuild, DatasetAdapter, ExtractionError, SourceHandle,
    SourceMissingError, frames_to_video,
)
from datasets.manifest import SliceRecord

REPO = "https://github.com/guiggh/hand_pose_action"
REQUEST_FORM = "https://goo.gl/forms/FIsXpYVIUov0j7Wv2"
_FRAME_EXTENSIONS = (".jpg", ".jpeg")
_PADDINGS = (6, 4)


class _TakeLocation:
    """Where one take's color frames live: a directory or a zip archive."""

    def __init__(self, kind: str, base: Path | zipfile.ZipFile,
                 member_prefix: str, extension: str, padding: int):
        self.kind = kind                      # "dir" | "zip"
        self.base = base
        self.member_prefix = member_prefix    # e.g. "Subject_1/pour_milk/1/color_"
        self.extension = extension            # ".jpeg"
        self.padding = padding                # 6 or 4


class FphaAdapter(DatasetAdapter):
    dataset_id = "FPHA"
    auto_download = False
    manual_instructions = (
        "FPHA is released for academic research only and obtained through "
        f"the official request form: {REQUEST_FORM} (see {REPO}). After the "
        "form you receive the download links; fetch the video archives for "
        "Subjects 1/2/4/5/6, keep the Subject_N.zip archives and/or the "
        "extracted Subject_N/ folders (inside the full download they sit "
        "under Video_files/), and pass that directory as --source-root. "
        "The color frames (color_*.jpeg) are the only members used.")

    def sequence_parts(self, record: SliceRecord) -> tuple[str, str, str]:
        parts = record.source_sequence.split("/")
        if len(parts) != 3 or not parts[0].startswith("Subject_"):
            raise ExtractionError(
                f"{record.slice_id}: unexpected FPHA source_sequence "
                f"{record.source_sequence!r}")
        return tuple(parts)  # type: ignore[return-value]

    def unique_source_keys(self, records: list[SliceRecord]) -> list[str]:
        return sorted({record.source_sequence for record in records})

    def describe_source(self, key: str) -> dict:
        subject = key.split("/")[0]
        return {"key": key, "kind": "official take (color frames)",
                "path_in_release": f".../{key}/color_*.jpeg",
                "archive": f"{subject}.zip (or Video_files/{subject}/...)"}

    # -- locating -----------------------------------------------------------

    def locate_source(self, record: SliceRecord, source_root: Path) -> SourceHandle:
        subject, action, take = self.sequence_parts(record)
        location = self._find_take(source_root, subject, action, take)
        if location is None:
            raise SourceMissingError(
                f"{record.slice_id}: color frames for {subject}/{action}/{take} "
                f"not found under {source_root} (expected "
                f"{source_root}/Video_files/{subject}/{action}/{take}/color/ or "
                f"{source_root}/{subject}/{action}/{take}/, or the take inside "
                f"{subject}.zip). Request FPHA via {REQUEST_FORM}, download the "
                f"subject archives, and pass the directory via --source-root")
        if location.kind == "zip":
            return SourceHandle(record.slice_id, location.base, "zip",
                                detail={"member_prefix": location.member_prefix,
                                        "extension": location.extension,
                                        "padding": location.padding})
        # dir layouts: base IS the directory holding the color_*.jpeg files
        return SourceHandle(record.slice_id, location.base, "frames_dir",
                            detail={"member_prefix": location.member_prefix,
                                    "extension": location.extension,
                                    "padding": location.padding})

    def _find_take(self, root: Path, subject: str,
                   action: str, take: str) -> _TakeLocation | None:
        layouts = [
            # documented release layouts, most specific first
            (root / "Video_files" / subject / action / take, f"color/color_"),
            (root / "Video_files" / subject / action / take, f"color_"),
            (root / subject / action / take, f"color/color_"),
            (root / subject / action / take, f"color_"),
        ]
        for base, prefix in layouts:
            if not base.is_dir():
                continue
            color_dir = base / "color" if prefix.startswith("color/") else base
            found = self._probe_frames_dir(color_dir)
            if found is not None:
                extension, padding = found
                member_prefix = (f"{subject}/{action}/{take}/color/color_"
                                 if prefix.startswith("color/")
                                 else f"{subject}/{action}/{take}/color_")
                return _TakeLocation("dir", color_dir, member_prefix,
                                     extension, padding)
        # zip archives: Subject_N.zip with either internal layout
        for zip_path in (root / f"{subject}.zip",
                         root / "Video_files" / f"{subject}.zip"):
            if not zip_path.is_file():
                continue
            with zipfile.ZipFile(zip_path) as archive:
                names = set(archive.namelist())
                for internal in (f"{subject}/{action}/{take}/color/",
                                 f"{subject}/{action}/{take}/",
                                 f"Video_files/{subject}/{action}/{take}/color/"):
                    found = self._probe_zip_prefix(names, internal)
                    if found is not None:
                        extension, padding = found
                        return _TakeLocation(
                            "zip", zip_path,
                            f"{internal}color_", extension, padding)
        # fallback walk: the take directory may sit under extra wrapper
        # levels, but its path must still end with <subject>/<action>/<take>
        # — another subject's same-numbered take is never a match
        take_path = Path(subject) / action / take
        for hit in root.rglob(take):
            if not hit.is_dir() or hit.parts[-3:] != take_path.parts:
                continue
            for color_dir in (hit / "color", hit):
                found = self._probe_frames_dir(color_dir)
                if found is not None:
                    extension, padding = found
                    prefix = (f"{take_path.as_posix()}/color/color_"
                              if color_dir != hit
                              else f"{take_path.as_posix()}/color_")
                    return _TakeLocation("dir", color_dir, prefix,
                                         extension, padding)
        return None

    @staticmethod
    def _probe_frames_dir(color_dir: Path) -> tuple[str, int] | None:
        if not color_dir.is_dir():
            return None
        for entry in sorted(color_dir.iterdir()):
            if not entry.is_file():
                continue
            stem, extension = entry.stem, entry.suffix.lower()
            if extension in _FRAME_EXTENSIONS and stem.startswith("color_"):
                digits = stem[len("color_"):]
                if digits.isdigit():
                    return extension, len(digits)
        return None

    @staticmethod
    def _probe_zip_prefix(names: set[str], internal: str) -> tuple[str, int] | None:
        for name in sorted(names):
            if not name.startswith(internal + "color_"):
                continue
            filename = name.rsplit("/", 1)[-1]
            stem, dot, extension = filename.partition(".")
            if dot and f".{extension.lower()}" in _FRAME_EXTENSIONS \
                    and stem.startswith("color_"):
                digits = stem[len("color_"):]
                if digits.isdigit():
                    return f".{extension.lower()}", len(digits)
        return None

    # -- extraction -----------------------------------------------------------

    def extract_clip(self, record: SliceRecord, handle: SourceHandle,
                     clip_dir: Path, fmt: str) -> ClipBuild:
        first, last = record.window_bounds
        frame_ids = range(first, last + 1)
        provenance = {
            "source_file": handle.path.name if handle.path.is_file()
            else handle.path.parent.name,
            "camera_stream": record.camera_stream,
            "frame_ids": record.source_frame_ids,
            "index_basis": "0-based index into the take's color frames",
        }
        staging = clip_dir / ".staging"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            if handle.kind == "zip":
                self._stage_from_zip(handle, frame_ids, staging)
            else:
                self._stage_from_dir(handle, frame_ids, staging)
            if fmt == "frames":
                frames_dir = clip_dir / "frames"
                frames_dir.mkdir(exist_ok=True)
                staged_files = sorted(staging.iterdir())
                for staged in staged_files:
                    shutil.copyfile(staged, frames_dir / staged.name)
                extension = staged_files[0].suffix.lstrip(".")
                return self.finish_frames_build(
                    record, clip_dir, frames_dir, extension,
                    record.frame_count, provenance)
            video_path = clip_dir / "video.mp4"
            extension = sorted(staging.iterdir())[0].suffix.lstrip(".")
            frames_to_video(staging, f"%06d.{extension}", record.frame_count,
                            record.fps, video_path)
            return self.finish_video_build(record, clip_dir, video_path, provenance)
        finally:
            shutil.rmtree(staging, ignore_errors=True)

    def _stage_from_zip(self, handle: SourceHandle, frame_ids, staging: Path) -> None:
        detail = handle.detail
        with zipfile.ZipFile(handle.path) as archive:
            for local_index, frame_id in enumerate(frame_ids):
                member = (f"{detail['member_prefix']}"
                          f"{frame_id:0{detail['padding']}d}{detail['extension']}")
                try:
                    data = archive.read(member)
                except KeyError:
                    raise ExtractionError(
                        f"{handle.path.name}: missing color frame member {member}")
                (staging / f"{local_index:06d}{detail['extension']}").write_bytes(data)

    def _stage_from_dir(self, handle: SourceHandle, frame_ids, staging: Path) -> None:
        detail = handle.detail
        for local_index, frame_id in enumerate(frame_ids):
            src = handle.path / (f"color_{frame_id:0{detail['padding']}d}"
                                 f"{detail['extension']}")
            if not src.is_file():
                raise ExtractionError(f"{handle.slice_id}: missing {src.name}")
            shutil.copyfile(src, staging / f"{local_index:06d}{detail['extension']}")
