"""Adapter base class and shared media helpers.

Every source dataset is behind one DatasetAdapter. The adapter knows how
to (1) name the unique source files a set of slices needs, (2) locate
those files in a user-provided local source root, (3) extract the exact
RGB window of a slice into a standard clip directory, and (4) plan (and
for automatic sources, perform) legal downloads. It never produces
predictions, metrics, GT, or a different sample selection — the frozen
Source Manifest is the only roster.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path

from egohoir_eval.datasets.manifest import SliceRecord


class SourceMissingError(RuntimeError):
    """The source media for a slice cannot be found in the given root."""


class ExtractionError(RuntimeError):
    """A clip could not be extracted from its (present) source media."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def require_ffmpeg() -> None:
    if not ffmpeg_available():
        raise ExtractionError(
            "ffmpeg/ffprobe are required for clip extraction and probing but were "
            "not found on PATH; install ffmpeg (e.g. apt-get install ffmpeg)")


def run_ffmpeg(command: list[str], *, what: str) -> None:
    """Run an ffmpeg/ffprobe command, raising ExtractionError on failure."""
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        tail = result.stderr.decode("utf-8", errors="replace").strip().splitlines()[-6:]
        raise ExtractionError(f"{what} failed (exit {result.returncode}): {' | '.join(tail)}")


def probe_video(path: Path) -> dict:
    """ffprobe the first video stream: width/height/fps/nb_frames/duration."""
    require_ffmpeg()
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries",
         "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration",
         "-of", "json", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise ExtractionError(f"ffprobe failed on {path}")
    payload = json.loads(result.stdout.decode("utf-8"))
    streams = payload.get("streams") or []
    if not streams:
        raise ExtractionError(f"no video stream in {path}")
    return streams[0]


def count_decoded_frames(path: Path) -> int:
    """Authoritative frame count: count decoded packets (the codec-header
    nb_frames field is unreliable for some containers)."""
    require_ffmpeg()
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
         "-show_entries", "stream=nb_read_packets", "-of", "json", str(path)],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if result.returncode != 0:
        raise ExtractionError(f"packet count failed for {path}")
    payload = json.loads(result.stdout.decode("utf-8"))
    streams = payload.get("streams") or [{}]
    packets = streams[0].get("nb_read_packets")
    if packets is None:
        raise ExtractionError(f"no packet count for {path}")
    return int(packets)


VIDEO_ENCODER_ARGS = [
    "-c:v", "libx264", "-preset", "medium", "-crf", "18",
    "-pix_fmt", "yuv420p", "-video_track_timescale", "15360",
    "-movflags", "+faststart",
]


def cut_video_window(src: Path, first: int, count: int, dst: Path, fps: int) -> None:
    """Cut frames [first, first+count) of a source video, re-encoded.

    Frame-index-based trimming (decode from the start, select the exact
    frame range) — never time-based seeking, so arbitrary windows
    (including the non-zero HOI4D starts) are frame-exact.
    """
    require_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    # No shell involved: commas inside the select expression are escaped for
    # ffmpeg's filtergraph parser, and the filter separator stays unescaped.
    select_expr = f"select=between(n\\,{first}\\,{first + count - 1})"
    run_ffmpeg(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-map", "0:v:0",
         "-vf", f"{select_expr},setpts=PTS-STARTPTS",
         "-fps_mode", "cfr", "-r", str(fps), *VIDEO_ENCODER_ARGS, str(dst)],
        what=f"cutting window {first}..{first + count - 1} of {src.name}")


def decode_video_window(src: Path, first: int, count: int, frames_dir: Path) -> None:
    """Decode frames [first, first+count) of a source video into `frames_dir` as
    `%06d.png`, numbered from 0 — the `frames` output of a source that is a video.
    Frame-index-based like `cut_video_window`; every decoded frame is kept, so the
    frame rate is whatever the source carries."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    require_ffmpeg()
    last = first + count - 1
    run_ffmpeg(
        ["ffmpeg", "-v", "error", "-y", "-i", str(src),
         "-map", "0:v:0",
         "-vf", f"select=between(n\\,{first}\\,{last})",
         "-vsync", "0", "-start_number", "0",
         str(frames_dir / "%06d.png")],
        what=f"decoding window {first}..{last} of {src.name}")


def frames_to_video(frames_dir: Path, pattern: str, count: int, fps: int,
                    dst: Path) -> None:
    """Encode an image sequence (%06d pattern) into the standard clip MP4.

    The framerate is set on the image2 *input* demuxer (-framerate), never
    as an output -r: with a 25fps-default input and an output -r, ffmpeg
    CFR-resamples (duplicating frames and truncating the tail) while the
    frame count still comes out right — content order must not depend on
    that.
    """
    require_ffmpeg()
    dst.parent.mkdir(parents=True, exist_ok=True)
    run_ffmpeg(
        ["ffmpeg", "-v", "error", "-y",
         "-framerate", str(fps), "-start_number", "0",
         "-i", str(frames_dir / pattern),
         "-frames:v", str(count),
         *VIDEO_ENCODER_ARGS, str(dst)],
        what=f"encoding {pattern} sequence from {frames_dir}")


@dataclass
class ClipBuild:
    """Result of extracting one slice into its clip directory."""
    slice_id: str
    dataset: str
    frame_count: int
    fps: int
    resolution: str
    format: str                      # "video" | "frames"
    video_path: Path | None = None
    frames_path: Path | None = None
    provenance: dict = field(default_factory=dict)


@dataclass(frozen=True)
class SourceHandle:
    """A located source medium for one slice."""
    slice_id: str
    path: Path                       # file (tar/zip/video) on disk
    kind: str                        # "tar" | "zip" | "video" | "frames_dir"
    detail: dict = field(default_factory=dict)


class DatasetAdapter(ABC):
    """One source dataset behind the benchmark's clip pool."""

    dataset_id: str = ""
    auto_download: bool = False      # legal unattended download supported?
    manual_instructions: str = ""

    # -- planning ---------------------------------------------------------

    @abstractmethod
    def unique_source_keys(self, records: list[SliceRecord]) -> list[str]:
        """Canonical identity of each distinct source medium needed.

        One key per medium: clips sharing a medium download/locate it once.
        """

    # -- locating ---------------------------------------------------------

    @abstractmethod
    def locate_source(self, record: SliceRecord, source_root: Path) -> SourceHandle:
        """Find the source medium of one slice inside a local source root.

        Raises SourceMissingError with a helpful message when absent.
        """

    # -- extraction -------------------------------------------------------

    @abstractmethod
    def extract_clip(self, record: SliceRecord, handle: SourceHandle,
                     clip_dir: Path, fmt: str) -> ClipBuild:
        """Extract the slice's exact RGB window into clip_dir.

        fmt: "video" (clips/<slice_id>/video.mp4) or "frames"
        (clips/<slice_id>/frames/%06d.<ext> — byte-copies when the source
        is an image sequence).
        """

    # -- download ---------------------------------------------------------

    def download_items(self, records: list[SliceRecord], cache_dir: Path) -> list:
        """DownloadPlan items for this adapter (empty when manual-only)."""
        from egohoir_eval.datasets.download import ManualItem
        return [ManualItem(key=key, instructions=self.manual_instructions)
                for key in self.unique_source_keys(records)]

    # -- shared helpers ----------------------------------------------------

    def finish_frames_build(self, record: SliceRecord,
                            frames_dir: Path, extension: str,
                            count: int, provenance: dict) -> ClipBuild:
        return ClipBuild(
            slice_id=record.slice_id, dataset=record.dataset,
            frame_count=count, fps=record.fps,
            resolution=record.resolution, format="frames",
            frames_path=frames_dir, provenance=provenance)

    def finish_video_build(self, record: SliceRecord,
                           video_path: Path, provenance: dict) -> ClipBuild:
        stream = probe_video(video_path)
        count = count_decoded_frames(video_path)
        if count != record.frame_count:
            raise ExtractionError(
                f"{record.slice_id}: built video has {count} frames, "
                f"manifest declares {record.frame_count}")
        width, height = stream.get("width"), stream.get("height")
        expected_w, expected_h = record.resolution_wh
        if (width, height) != (expected_w, expected_h):
            raise ExtractionError(
                f"{record.slice_id}: built video is {width}x{height}, "
                f"manifest declares {expected_w}x{expected_h}")
        return ClipBuild(
            slice_id=record.slice_id, dataset=record.dataset,
            frame_count=count, fps=record.fps,
            resolution=record.resolution, format="video",
            video_path=video_path, provenance=provenance)
