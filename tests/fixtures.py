"""Synthetic engineering fixtures for the dataset toolkit tests.

Everything here is procedural: tiny JPEGs, tiny MP4s, fake clip tars and
zips shaped like the official layouts. No benchmark data, no real
recordings, no network. Tests that need ffmpeg are skipped when it is
absent — unless EGOHOIR_REQUIRE_FFMPEG is set (CI), in which case a missing
ffmpeg fails the test instead: the dataset toolkit cannot build a single
clip without it, so an environment without it must not report green.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

import pytest

ffmpeg = pytest.importorskip("shutil").which("ffmpeg")


def require_ffmpeg():
    if not ffmpeg:
        if os.environ.get("EGOHOIR_REQUIRE_FFMPEG"):
            pytest.fail("ffmpeg is required (EGOHOIR_REQUIRE_FFMPEG is set) but was not found on PATH")
        pytest.skip("ffmpeg not available")
    return ffmpeg


def make_jpeg(path: Path, color: str, size: str = "32x24") -> None:
    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-v", "error", "-y", "-f", "lavfi",
         "-i", f"color=c={color}:s={size}", "-frames:v", "1", str(path)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def make_video(path: Path, frames: int, size: str = "32x24",
               fps: int = 30) -> None:
    """A decodable video with distinct, numbered frames (exactly `frames`)."""
    require_ffmpeg()
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [ffmpeg, "-v", "error", "-y",
         "-f", "lavfi", "-i", f"testsrc2=s={size}:r={fps}",
         "-vf", f"drawtext=text='%{{n}}':fontcolor=white:fontsize=12",
         "-frames:v", str(frames), "-pix_fmt", "yuv420p",
         str(path)],
        check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def make_hot3d_tar(tar_path: Path, slice_id: str, frames: int = 8,
                   streams=("214-1", "1201-1"), evil_member: bool = False) -> None:
    """A fake official clip tar: NNNNNN.image_<stream>.jpg + metadata."""
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as archive:
        for frame_id in range(frames):
            jpeg = tar_path.parent / f"frame-{frame_id}.jpg"
            make_jpeg(jpeg, _color_for(frame_id))
            for stream in streams:
                archive.add(jpeg, arcname=f"{frame_id:06d}.image_{stream}.jpg")
        info = tar_path.parent / "000000.info.json"
        info.write_text('{"device": "Aria"}\n', encoding="utf-8")
        archive.add(info, arcname="000000.info.json")
        if evil_member:
            evil = tar_path.parent / "evil.jpg"
            make_jpeg(evil, "red")
            archive.add(evil, arcname="../evil_escape.jpg")


def _color_for(frame_id: int) -> str:
    palette = ["red", "green", "blue", "yellow", "cyan", "magenta",
               "orange", "purple"]
    return palette[frame_id % len(palette)]


def make_fpha_dir(root: Path, subject: str, action: str, take: str,
                  frames: int, layout: str = "videofiles", padding: int = 6) -> Path:
    """Fake FPHA color-frame tree in one of the documented layouts."""
    if layout == "videofiles":
        color_dir = root / "Video_files" / subject / action / take / "color"
    else:
        color_dir = root / subject / action / take
    color_dir.mkdir(parents=True, exist_ok=True)
    for frame_id in range(frames):
        make_jpeg(color_dir / f"color_{frame_id:0{padding}d}.jpeg",
                  _color_for(frame_id))
    return color_dir


def make_fpha_zip(root: Path, subject: str, action: str, take: str,
                  frames: int, padding: int = 6) -> Path:
    """Fake official Subject_N.zip holding one take's color members."""
    zip_path = root / f"{subject}.zip"
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for frame_id in range(frames):
            jpeg = root / f"tmp-{frame_id}.jpg"
            make_jpeg(jpeg, _color_for(frame_id))
            archive.write(jpeg, arcname=(
                f"{subject}/{action}/{take}/color_"
                f"{frame_id:0{padding}d}.jpeg"))
            jpeg.unlink()
    return zip_path


def make_h2o_tree(root: Path, subject: str, group: str, take: str,
                  frames: int, as_frames: bool = False,
                  outer_v1_1: bool = True) -> Path:
    base = (root / f"subject{subject}_ego_v1_1" if outer_v1_1 else root) \
        / f"subject{subject}_ego" / group / take
    base.mkdir(parents=True, exist_ok=True)
    if as_frames:
        frames_dir = base / "cam4"
        frames_dir.mkdir(exist_ok=True)
        for frame_id in range(frames):
            make_jpeg(frames_dir / f"{frame_id:06d}.jpg", _color_for(frame_id))
        return frames_dir
    video = base / "cam4.mp4"
    make_video(video, frames, fps=30)
    return video


def make_h2o_official_tree(root: Path, subject: str, group: str, take: str,
                            frames: int) -> Path:
    """The official archive layout: full-resolution cam4/rgb/*.png frames
    next to rgb256 thumbnails (smaller, to catch a wrong pick) and the
    annotation modalities. Returns the cam4/rgb directory."""
    cam4 = root / f"subject{subject}_ego" / group / take / "cam4"
    rgb = cam4 / "rgb"
    rgb.mkdir(parents=True)
    for frame_id in range(frames):
        make_jpeg(rgb / f"{frame_id:06d}.png", _color_for(frame_id))
        make_jpeg(cam4 / "rgb256" / f"{frame_id:06d}.jpg", "black", size="16x12")
    for modality in ("depth", "hand_pose", "obj_pose"):
        (cam4 / modality).mkdir()
    return rgb


def make_hoi4d_tree(root: Path, sequence: str, frames: int) -> Path:
    video = root / Path(sequence) / "align_rgb" / "image.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    make_video(video, frames, fps=15)
    return video


def synthetic_manifest(tmp_path: Path, rows: list[dict]) -> Path:
    """Write a small manifest TSV shaped like the frozen one (tests only)."""
    columns = ["slice_id", "dataset", "frame_count", "fps", "resolution",
               "source_release", "source_sequence", "camera_stream",
               "source_frame_ids", "object_prompt"]
    lines = ["\t".join(columns)]
    for row in rows:
        lines.append("\t".join(str(row.get(column, "")) for column in columns))
    path = tmp_path / "manifest.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
