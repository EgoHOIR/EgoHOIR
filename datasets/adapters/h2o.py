"""H2O adapter — official `subject{N}_ego_v1_1` archives, cam4 stream.

Source release `H2O-subject_ego_v1_1`: the official per-subject archives
from the H2O portal (registration + ETH terms of use, academic-only,
no redistribution). The evaluated stream is the egocentric `cam4`
(1280x720, ~30 Hz) of sequence `subject{N}_ego/{group}/{take}`;
`source_frame_ids` are 0-based indices into that stream (the pool
windows are all 0..149).

Acquisition: manual by design — register at https://h2odataset.ethz.ch/
(credentials are emailed, valid 7 days), download the subject archives,
extract, and pass the root via --source-root. The toolkit never
re-hosts or proxies H2O media.

Layout: the official per-subject archives (`subject{N}_ego_v1_1.tar.gz`)
hold the egocentric stream as full-resolution PNG frames at
`subject{N}_ego/<group>/<take>/cam4/rgb/%06d.png`, next to `rgb256`
thumbnails and the annotation modalities — only `cam4/rgb` is ever read.
Tolerance: a cam4 video file (cam4.mp4/avi/mov/mkv) or a frame directory
(cam4/*.jpg|png) is accepted as well, with or without the outer
`subject{N}_ego_v1_1` directory level. A root that is itself the
sequence directory (`.../subject{N}_ego/<group>/<take>`) is accepted too;
a cam4 medium directly under any other root is never matched — it could
belong to any of the 60 sequences.
"""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from datasets.adapters.base import (
    ClipBuild, DatasetAdapter, ExtractionError, SourceHandle,
    SourceMissingError, cut_video_window, frames_to_video,
    require_ffmpeg, run_ffmpeg,
)
from datasets.manifest import SliceRecord

PORTAL = "https://h2odataset.ethz.ch/"
PROJECT_PAGE = "http://www.taeinkwon.com/projects/h2o"
_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")
_FRAME_EXTENSIONS = (".jpg", ".jpeg", ".png")
_SUBJECT_SEQUENCE = re.compile(r"^subject(\d+)_ego/([^/]+)/([^/]+)$")


class H2oAdapter(DatasetAdapter):
    dataset_id = "H2O"
    auto_download = False
    manual_instructions = (
        "H2O requires registration: fill the form and accept the ETH terms "
        f"at {PORTAL} (credentials arrive by email and are valid for 7 days). "
        "Download the per-subject archives you need, extract them, and pass "
        "the root directory containing subject{N}_ego/... via --source-root. "
        "The v1 pool needs only the subject1 and subject3 archives (30 clips "
        "each) — subjects 2 and 4 can be skipped. Academic-use only, no "
        "redistribution; the toolkit will never download or re-host this "
        f"source. Project page: {PROJECT_PAGE}")

    def sequence_parts(self, record: SliceRecord) -> tuple[str, str, str]:
        match = _SUBJECT_SEQUENCE.match(record.source_sequence)
        if match is None:
            raise ExtractionError(
                f"{record.slice_id}: unexpected H2O source_sequence "
                f"{record.source_sequence!r}")
        subject, group, take = match.groups()
        return subject, group, take

    def cam4_candidates(self, record: SliceRecord, root: Path) -> list[Path]:
        subject, group, take = self.sequence_parts(record)
        sequence_dir = Path(f"subject{subject}_ego") / group / take
        bases = [
            root / f"subject{subject}_ego_v1_1" / sequence_dir,
            root / sequence_dir,
        ]
        if root.parts[-3:] == (f"subject{subject}_ego", group, take):
            bases.append(root)  # the root is this sequence's directory itself
        candidates: list[Path] = []
        for base in bases:
            candidates.append(base / "cam4.mp4")
            for extension in _VIDEO_EXTENSIONS:
                candidates.append(base / f"cam4{extension}")
            candidates.append(base / "cam4")  # frame directory
            candidates.append(base / "cam4" / "rgb")  # official archive frames
        return candidates

    def unique_source_keys(self, records: list[SliceRecord]) -> list[str]:
        return sorted({record.source_sequence for record in records})

    def describe_source(self, key: str) -> dict:
        return {"key": key, "kind": "official archive frames (cam4 stream)",
                "path_in_release": f".../{key}/cam4/rgb/"}

    def locate_source(self, record: SliceRecord, source_root: Path) -> SourceHandle:
        for candidate in self.cam4_candidates(record, source_root):
            if candidate.is_file() and candidate.suffix.lower() in _VIDEO_EXTENSIONS:
                return SourceHandle(record.slice_id, candidate, "video")
            if candidate.is_dir():
                frames = sorted(
                    p for p in candidate.iterdir()
                    if p.is_file() and p.suffix.lower() in _FRAME_EXTENSIONS)
                if frames:
                    return SourceHandle(record.slice_id, candidate, "frames_dir")
        subject, group, take = self.sequence_parts(record)
        raise SourceMissingError(
            f"{record.slice_id}: cam4 stream for subject{subject}_ego/{group}/{take} "
            f"not found under {source_root} (expected e.g. "
            f"{source_root}/subject{subject}_ego_v1_1/subject{subject}_ego/"
            f"{group}/{take}/cam4/rgb/ (official archive) or .../cam4.mp4). "
            f"Register at {PORTAL}, download the "
            f"subject{subject} archive, extract, and pass the root via --source-root")

    def extract_clip(self, record: SliceRecord, handle: SourceHandle,
                     clip_dir: Path, fmt: str) -> ClipBuild:
        first, last = record.window_bounds
        count = last - first + 1
        provenance = {
            "source_file": handle.path.name,
            "camera_stream": record.camera_stream,
            "frame_ids": record.source_frame_ids,
            "index_basis": "0-based index into the native cam4 stream",
        }
        if handle.kind == "frames_dir":
            return self._extract_from_frames(record, handle, clip_dir, fmt,
                                             first, count, provenance)
        if fmt == "frames":
            frames_dir = clip_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            from datasets.adapters.base import _run
            require_ffmpeg()
            _run(["ffmpeg", "-v", "error", "-y", "-i", str(handle.path),
                  "-map", "0:v:0",
                  "-vf", f"select=between(n\\,{first}\\,{last})",
                  "-vsync", "0", "-start_number", "0",
                  str(frames_dir / "%06d.png")],
                 what=f"decoding window {first}..{last} of {handle.path.name}")
            return self.finish_frames_build(
                record, clip_dir, frames_dir, "png", count, provenance)
        video_path = clip_dir / "video.mp4"
        cut_video_window(handle.path, first, count, video_path, record.fps)
        return self.finish_video_build(record, clip_dir, video_path, provenance)

    def _extract_from_frames(self, record: SliceRecord, handle: SourceHandle,
                             clip_dir: Path, fmt: str, first: int, count: int,
                             provenance: dict) -> ClipBuild:
        require_ffmpeg()
        extension = handle.path.joinpath(next(
            p.name for p in sorted(handle.path.iterdir())
            if p.suffix.lower() in _FRAME_EXTENSIONS)).suffix.lower().lstrip(".")
        staging = clip_dir / ".staging"
        if staging.exists():
            import shutil
            shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir(parents=True)
        try:
            import shutil
            for local_index, frame_id in enumerate(range(first, first + count)):
                src = handle.path / self._frame_name(handle.path, frame_id)
                if not src.is_file():
                    raise ExtractionError(
                        f"{record.slice_id}: cam4 frame {frame_id} missing "
                        f"({src.name} not found)")
                shutil.copyfile(src, staging / f"{local_index:06d}.{extension}")
            if fmt == "frames":
                frames_dir = clip_dir / "frames"
                frames_dir.mkdir(exist_ok=True)
                for staged in sorted(staging.iterdir()):
                    shutil.copyfile(staged, frames_dir / staged.name)
                return self.finish_frames_build(
                    record, clip_dir, frames_dir, extension, count, provenance)
            video_path = clip_dir / "video.mp4"
            frames_to_video(staging, f"%06d.{extension}", count,
                            record.fps, video_path)
            return self.finish_video_build(record, clip_dir, video_path, provenance)
        finally:
            import shutil
            shutil.rmtree(staging, ignore_errors=True)

    @staticmethod
    def _frame_name(frames_dir: Path, frame_id: int) -> str:
        """Match the directory's zero-padding convention for a frame id."""
        for padding in (6, 5, 4):
            for stem in (f"{frame_id:0{padding}d}", str(frame_id)):
                for extension in _FRAME_EXTENSIONS:
                    candidate = frames_dir / f"{stem}{extension}"
                    if candidate.is_file():
                        return candidate.name
        raise ExtractionError(f"no frame file for id {frame_id} in {frames_dir}")
