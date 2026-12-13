"""HOI4D adapter — native release `align_rgb` videos.

Source release `HOI4D_release`: the public HOI4D distribution
(hoi4d.github.io, CC BY-NC 4.0), organized per capture sequence
`<ZY-capture>/H*/C*/N*/S*/s*/T*/`; the evaluated stream is
`align_rgb/image.mp4` (camera1, 1920x1080, 15 Hz).

Index semantics: `source_frame_ids` are 0-based frame indices into that
`image.mp4` (the release provides no sensor timestamps). Windows are
contiguous but NOT always anchored at 0 — 14 pool slices start at a
non-zero index — so extraction is frame-index-based, never time-based.

Acquisition: manual (OneDrive/Baidu modality archives listed on the
official page; only the RGB-Video archive is needed). Point the adapter
at the extracted release root via --source-root.
"""
from __future__ import annotations

from pathlib import Path

from datasets.adapters.base import (
    ClipBuild, DatasetAdapter, SourceHandle, SourceMissingError,
    cut_video_window,
)
from datasets.manifest import SliceRecord

OFFICIAL_PAGE = "https://hoi4d.github.io/"
INSTRUCTIONS_REPO = "https://github.com/leolyliu/HOI4D-Instructions"


class Hoi4dAdapter(DatasetAdapter):
    dataset_id = "HOI4D"
    auto_download = False
    manual_instructions = (
        "HOI4D is distributed as per-modality archives (RGB Video, Depth, "
        "CAD, annotations, ...) via OneDrive / Baidu shares on the official "
        "page. Only the RGB Video archive is needed. Download it from "
        f"{OFFICIAL_PAGE}, extract it (it unpacks into one HOI4D_release/ "
        "folder), and pass that folder or any folder above it as "
        "--source-root. "
        f"Layout reference: {INSTRUCTIONS_REPO}. License: CC BY-NC 4.0.")

    def relative_video(self, record: SliceRecord) -> Path:
        return Path(record.source_sequence) / "align_rgb" / "image.mp4"

    def unique_source_keys(self, records: list[SliceRecord]) -> list[str]:
        return sorted({str(self.relative_video(record).as_posix())
                       for record in records})

    def describe_source(self, key: str) -> dict:
        return {"key": key, "kind": "native align_rgb video",
                "path_in_release": key}

    def locate_source(self, record: SliceRecord, source_root: Path) -> SourceHandle:
        relative = self.relative_video(record)
        candidate = source_root / relative
        if candidate.is_file():
            return SourceHandle(record.slice_id, candidate, "video")
        parts = relative.parts
        for hit in source_root.rglob(relative.name):
            if not hit.is_file():
                continue
            # extra wrapper levels above the capture folder are tolerated,
            # but the path must still end with this slice's own sequence —
            # another sequence's align_rgb/image.mp4 is never a match
            if hit.parts[-len(parts):] == parts:
                return SourceHandle(record.slice_id, hit, "video")
        raise SourceMissingError(
            f"{record.slice_id}: {relative.as_posix()} not found under "
            f"{source_root} (extract the official HOI4D RGB release and pass "
            f"its root via --source-root; see {OFFICIAL_PAGE})")

    def extract_clip(self, record: SliceRecord, handle: SourceHandle,
                     clip_dir: Path, fmt: str) -> ClipBuild:
        first, last = record.window_bounds
        count = last - first + 1
        provenance = {
            "source_file": handle.path.name,
            "camera_stream": record.camera_stream,
            "frame_ids": record.source_frame_ids,
            "index_basis": "0-based frame index into align_rgb/image.mp4",
        }
        if fmt == "frames":
            frames_dir = clip_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            from datasets.adapters.base import require_ffmpeg, _run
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
