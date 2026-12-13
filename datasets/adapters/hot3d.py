"""HOT3D adapter — official HOT3D-Clips Aria clip tars.

Source release `HOT3D-Aria`: the Aria half of the public HOT3D-Clips
distribution (Hugging Face `bop-benchmark/hot3d`, folder `train_aria`),
one tar per clip: `train_aria/clip-<slice_id>.tar`. Each tar carries 150
frames per camera stream; the evaluated stream is `214-1` (Aria RGB,
1408x1408, ~30 Hz): members `<frame_id:06d>.image_214-1.jpg`.

Index semantics: `source_frame_ids` are 0-based member ordinals of the
clip tar (the clips are pre-cut 150-frame excerpts of longer ADT
recordings — two pool slices may share an ADT `source_sequence` while
being different clips with different content; the slice id IS the clip).

Official channel: https://huggingface.co/datasets/bop-benchmark/hot3d
(public, not gated; HOT3D license agreement applies — see README).
"""
from __future__ import annotations

import tarfile
from pathlib import Path

from datasets.adapters.base import (
    ClipBuild, DatasetAdapter, ExtractionError, SourceHandle,
    SourceMissingError, frames_to_video,
)
from datasets.manifest import SliceRecord

HF_REPO = "bop-benchmark/hot3d"
HF_FOLDER = "train_aria"
STREAM_SUFFIX = ".image_214-1.jpg"


class Hot3dAdapter(DatasetAdapter):
    dataset_id = "HOT3D"
    auto_download = True

    def clip_tar_name(self, record: SliceRecord) -> str:
        return f"clip-{record.slice_id}.tar"

    def unique_source_keys(self, records: list[SliceRecord]) -> list[str]:
        # one tar per slice (the slice id is the clip id)
        return sorted({self.clip_tar_name(record) for record in records})

    def describe_source(self, key: str) -> dict:
        return {
            "key": key,
            "kind": "clip tar",
            "hf_path": f"{HF_FOLDER}/{key}",
            "url": f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{HF_FOLDER}/{key}",
            "contents": "150 frames x (Aria RGB 214-1 + 2 mono streams + per-frame metadata)",
            "note": "only the 214-1 JPEG members are used for the clip",
        }

    def locate_source(self, record: SliceRecord, source_root: Path) -> SourceHandle:
        name = self.clip_tar_name(record)
        candidates = [
            source_root / HF_FOLDER / name,   # HF snapshot layout
            source_root / name,               # flat layout
        ]
        for candidate in candidates:
            if candidate.is_file():
                return SourceHandle(record.slice_id, candidate, "tar")
        # last resort: one bounded walk for mirrors with extra nesting
        for hit in source_root.rglob(name):
            if hit.is_file():
                return SourceHandle(record.slice_id, hit, "tar")
        raise SourceMissingError(
            f"{record.slice_id}: {name} not found under {source_root} "
            f"(expected at {source_root / HF_FOLDER / name} or {source_root / name}; "
            f"download it from https://huggingface.co/datasets/{HF_REPO} "
            f"or pass the HOT3D source root via --source-root)")

    def download_items(self, records: list[SliceRecord], cache_dir: Path):
        from datasets.download import UrlItem, hf_resolve_url
        items = []
        for key in self.unique_source_keys(records):
            items.append(UrlItem(
                key=key, adapter=self.dataset_id,
                url=hf_resolve_url(HF_REPO, f"{HF_FOLDER}/{key}"),
                dest=cache_dir / HF_FOLDER / key,
                ref_url=f"https://huggingface.co/datasets/{HF_REPO}/tree/main/{HF_FOLDER}",
            ))
        return items

    def extract_clip(self, record: SliceRecord, handle: SourceHandle,
                     clip_dir: Path, fmt: str) -> ClipBuild:
        first, last = record.window_bounds
        wanted = {frame_id: f"{frame_id:06d}{STREAM_SUFFIX}"
                  for frame_id in range(first, last + 1)}
        clip_dir.mkdir(parents=True, exist_ok=True)
        staging: Path | None = None
        try:
            if fmt == "frames":
                frames_dir = clip_dir / "frames"
                frames_dir.mkdir(exist_ok=True)
                # byte-exact member payloads, written at the ordinal the
                # frame_id occupies in the selection — never at the
                # ordinal the tar happens to list them
                self._extract_members(handle.path, wanted, first, frames_dir)
                build = self.finish_frames_build(
                    record, clip_dir, frames_dir, "jpg", record.frame_count,
                    provenance=self._provenance(record, handle))
                return build
            # video: stage the exact JPEG members under ordinal names, encode
            staging = clip_dir / ".staging"
            if staging.exists():
                _rmtree(staging)
            staging.mkdir()
            self._extract_members(handle.path, wanted, first, staging)
            video_path = clip_dir / "video.mp4"
            frames_to_video(staging, "%06d.jpg", record.frame_count,
                            record.fps, video_path)
            return self.finish_video_build(
                record, clip_dir, video_path,
                provenance=self._provenance(record, handle))
        finally:
            if staging is not None:
                _rmtree(staging)

    def _provenance(self, record: SliceRecord, handle: SourceHandle) -> dict:
        return {
            "source_file": handle.path.name,
            "camera_stream": record.camera_stream,
            "member_pattern": f"{{frame_id:06d}}{STREAM_SUFFIX}",
            "frame_ids": record.source_frame_ids,
        }

    @staticmethod
    def _extract_members(tar_path: Path, wanted: dict[int, str],
                          first_frame_id: int, out_dir: Path) -> None:
        """Extract the wanted 214-1 members, ordered by frame id.

        The output ordinal of a member is its position in the frame
        selection (frame_id - first_frame_id), never the tar's listing
        order. Duplicate frame ids inside one archive are an error;
        members of other streams or outside the selection are ignored.
        """
        member_by_name = {name: frame_id for frame_id, name in wanted.items()}
        found: set[int] = set()
        with tarfile.open(tar_path, "r:") as archive:
            for member in archive:
                name = member.name.lstrip("./")
                frame_id = member_by_name.get(name)
                if frame_id is None or not member.isfile():
                    continue  # other camera stream / metadata / non-target
                if frame_id in found:
                    raise ExtractionError(
                        f"{tar_path.name}: duplicate frame id {frame_id:06d} "
                        f"in stream 214-1")
                data = archive.extractfile(member).read()
                (out_dir / f"{frame_id - first_frame_id:06d}.jpg").write_bytes(data)
                found.add(frame_id)
        missing = sorted(set(wanted) - found)
        if missing:
            names = [wanted[f] for f in missing]
            raise ExtractionError(
                f"{tar_path.name}: missing stream-214-1 members: "
                f"{names[:5]}{'...' if len(names) > 5 else ''}")


def _rmtree(path: Path) -> None:
    import shutil
    shutil.rmtree(path, ignore_errors=True)
