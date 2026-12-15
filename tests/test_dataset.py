"""Dataset toolkit: manifest parsing, adapters, downloader, batch
preparation, verification, and evaluation-toolkit compatibility."""
from __future__ import annotations

# ======================================================================
# from tests/test_toolkit.py
# ======================================================================

import hashlib
import http.server
import json
import os
import shutil
import tarfile
import threading
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from egohoir_eval.datasets.adapters import get_adapter
from egohoir_eval.datasets.adapters.base import (
    ExtractionError, SourceMissingError, count_decoded_frames, probe_video,
)
from egohoir_eval.datasets.manifest import (
    DEFAULT_MANIFEST_PATH, ManifestError, load_source_manifest,
    parse_frame_ids, resolve_dataset, validate_population,
)
from egohoir_eval.datasets.manifest import SliceRecord
from tests.fixtures import (
    make_fpha_dir, make_fpha_zip, make_h2o_official_tree, make_h2o_tree,
    make_hoi4d_tree, make_hot3d_tar, make_jpeg, make_video,
)

needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg") and not os.environ.get("EGOHOIR_REQUIRE_FFMPEG"),
    reason="ffmpeg not available")


# ==========================================================================
# frozen Source Manifest parsing (no ffmpeg needed)
# ==========================================================================

def test_packaged_manifest_loads_and_meets_population():
    records = load_source_manifest()
    assert len(records) == 522
    counts = {}
    for record in records:
        counts[record.dataset] = counts.get(record.dataset, 0) + 1
    assert counts == {"HOT3D": 281, "HOI4D": 133, "H2O": 60, "FPHA": 48}
    from egohoir_eval.datasets.manifest import EXPECTED_TOTAL_FRAMES
    assert sum(r.frame_count for r in records) == EXPECTED_TOTAL_FRAMES


def test_default_manifest_path_exists():
    assert DEFAULT_MANIFEST_PATH.is_file()


def test_frame_ids_parsing():
    assert parse_frame_ids("0-based:0..149") == (0, 149)
    assert parse_frame_ids("0-based:26..175") == (26, 175)
    for bad in ("0..149", "1-based:0..149", "0-based:0,5,9", "0-based:9..0",
                "", "0-based:149"):
        with pytest.raises(ManifestError):
            parse_frame_ids(bad)


def test_non_contiguous_selection_is_rejected_by_schema():
    # the encoding supports contiguous windows only; a non-contiguous cell
    # fails closed at parse time instead of being silently mangled
    with pytest.raises(ManifestError):
        parse_frame_ids("0-based:0;4;9")


def test_window_extent_must_equal_frame_count(tmp_path):
    header = ("slice_id\tdataset\tframe_count\tfps\tresolution\tsource_release\t"
              "source_sequence\tcamera_stream\tsource_frame_ids\tobject_prompt\n")
    row = ("s1\tHOI4D\t10\t15\t32x24\tHOI4D_release\tZY1/H1/C1/N1/S1/s01/T1\t"
           "camera1\t0-based:0..9\tmug\n")
    path = tmp_path / "m.tsv"
    path.write_text(header + row, encoding="utf-8")
    records = load_source_manifest(path, strict_population=False)
    assert records[0].frame_count == 10

    bad = row.replace("0-based:0..9", "0-based:0..5")
    path.write_text(header + bad, encoding="utf-8")
    with pytest.raises(ManifestError, match="window extent"):
        load_source_manifest(path, strict_population=False)


def test_duplicate_slice_ids_rejected(tmp_path):
    header = ("slice_id\tdataset\tframe_count\tfps\tresolution\tsource_release\t"
              "source_sequence\tcamera_stream\tsource_frame_ids\tobject_prompt\n")
    row = ("s1\tHOI4D\t2\t15\t32x24\tHOI4D_release\tZY1/H1/C1/N1/S1/s01/T1\t"
           "camera1\t0-based:0..1\tmug\n")
    path = tmp_path / "m.tsv"
    path.write_text(header + row + row, encoding="utf-8")
    with pytest.raises(ManifestError, match="duplicate"):
        load_source_manifest(path, strict_population=False)


def test_strict_population_rejects_wrong_counts(tmp_path):
    header = ("slice_id\tdataset\tframe_count\tfps\tresolution\tsource_release\t"
              "source_sequence\tcamera_stream\tsource_frame_ids\tobject_prompt\n")
    row = ("s1\tHOI4D\t2\t15\t32x24\tHOI4D_release\tZY1/H1/C1/N1/S1/s01/T1\t"
           "camera1\t0-based:0..1\tmug\n")
    path = tmp_path / "m.tsv"
    path.write_text(header + row, encoding="utf-8")
    with pytest.raises(ManifestError, match="counts"):
        load_source_manifest(path)


def test_frozen_manifest_frame_counts_match_windows():
    records = load_source_manifest()
    for record in records:
        first, last = record.window_bounds
        assert record.frame_count == last - first + 1


def test_dataset_aliases():
    assert resolve_dataset("hot3d") == "HOT3D"
    assert resolve_dataset("FPHA") == "FPHA"
    with pytest.raises(ManifestError):
        resolve_dataset("nope")
    with pytest.raises(ManifestError):
        resolve_dataset("all")


def test_object_prompt_display_convention():
    records = load_source_manifest()
    by_id = {r.slice_id: r for r in records}
    assert by_id["fpha-s-1-pour-liquid-soap-3"].object_prompt == "liquid_soap"
    assert by_id["fpha-s-1-pour-liquid-soap-3"].object_prompt_display() == "liquid soap"


def test_validate_population_passes_on_frozen_records():
    validate_population(load_source_manifest())


# ==========================================================================
# adapters on synthetic source trees (ffmpeg required)
# ==========================================================================

def _decode_gray(video: Path) -> list:
    """Decode a video to per-frame grayscale byte arrays."""
    import subprocess
    import numpy as np
    probe = probe_video(video)
    width, height = probe["width"], probe["height"]
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(video), "-map", "0:v:0",
         "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        stdout=subprocess.PIPE, check=True)
    frame_size = width * height
    raw = out.stdout
    assert len(raw) % frame_size == 0
    return [np.frombuffer(raw[i:i + frame_size], dtype=np.uint8)
            for i in range(0, len(raw), frame_size)]


def _mean_abs_diff(a, b) -> float:
    import numpy as np
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def hot3d_record(slice_id="009999", frames=8, first=0):
    return SliceRecord(
        slice_id=slice_id, dataset="HOT3D", frame_count=frames, fps=30,
        resolution="32x24", source_release="HOT3D-Aria",
        source_sequence="P0001_test", camera_stream="214-1",
        source_frame_ids=f"0-based:{first}..{first + frames - 1}",
        object_prompt="bowl")


def hoi4d_record(slice_id="hoi4d__T1", frames=8, first=0):
    return SliceRecord(
        slice_id=slice_id, dataset="HOI4D", frame_count=frames, fps=15,
        resolution="32x24", source_release="HOI4D_release",
        source_sequence="ZY1/H1/C1/N1/S1/s01/T1", camera_stream="camera1",
        source_frame_ids=f"0-based:{first}..{first + frames - 1}",
        object_prompt="mug")


def h2o_record(slice_id="h2o-s1-h1-2-id01-f000000-f000001"):
    return SliceRecord(
        slice_id=slice_id, dataset="H2O", frame_count=6, fps=30,
        resolution="32x24", source_release="H2O-subject_ego_v1_1",
        source_sequence="subject1_ego/h1/2", camera_stream="cam4",
        source_frame_ids="0-based:2..7", object_prompt="book")


def fpha_record(slice_id="fpha-s-1-pour-milk-9"):
    return SliceRecord(
        slice_id=slice_id, dataset="FPHA", frame_count=6, fps=30,
        resolution="32x24", source_release="FPHA-annotations-v1_1",
        source_sequence="Subject_1/pour_milk/9", camera_stream="color",
        source_frame_ids="0-based:2..7", object_prompt="milk")


class TestHot3dAdapter:
    def test_extract_video_and_frames(self, tmp_path):
        source_root = tmp_path / "src"
        make_hot3d_tar(source_root / "train_aria" / "clip-009999.tar",
                       "009999", frames=8)
        adapter = get_adapter("HOT3D")
        record = hot3d_record()
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id

        build = adapter.extract_clip(record, handle, clip_dir, "video")
        assert build.video_path.is_file()
        assert count_decoded_frames(build.video_path) == 8
        stream = probe_video(build.video_path)
        assert (stream["width"], stream["height"]) == (32, 24)

        build = adapter.extract_clip(record, handle, clip_dir, "frames")
        assert build.frames_path.is_dir()
        files = sorted(build.frames_path.glob("*.jpg"))
        assert [f.name for f in files] == [f"{i:06d}.jpg" for i in range(8)]

    def test_window_selection_not_always_first_frames(self, tmp_path):
        source_root = tmp_path / "src"
        make_hot3d_tar(source_root / "clip-009998.tar", "009998", frames=8)
        adapter = get_adapter("HOT3D")
        record = hot3d_record(slice_id="009998", frames=4, first=2)
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "frames")
        names = sorted(f.name for f in build.frames_path.glob("*.jpg"))
        assert names == [f"{i:06d}.jpg" for i in range(4)]

    def test_evil_tar_member_never_escapes(self, tmp_path):
        source_root = tmp_path / "src"
        make_hot3d_tar(source_root / "clip-009997.tar", "009997",
                       frames=4, evil_member=True)
        adapter = get_adapter("HOT3D")
        record = hot3d_record(slice_id="009997", frames=4)
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        adapter.extract_clip(record, handle, clip_dir, "frames")
        assert not (tmp_path / "out" / "evil_escape.jpg").exists()
        assert not (tmp_path / "src" / ".." / "evil_escape.jpg").exists()

    def test_missing_members_raise(self, tmp_path):
        source_root = tmp_path / "src"
        # tar with only 4 frames, but the record wants 8
        make_hot3d_tar(source_root / "clip-009996.tar", "009996", frames=4,
                       streams=("214-1",))
        adapter = get_adapter("HOT3D")
        record = hot3d_record(slice_id="009996", frames=8)
        handle = adapter.locate_source(record, source_root)
        with pytest.raises(ExtractionError, match="missing stream-214-1"):
            adapter.extract_clip(record, handle,
                                 tmp_path / "out" / "clips" / "x", "frames")

    def test_locate_missing_source_message(self, tmp_path):
        adapter = get_adapter("HOT3D")
        with pytest.raises(SourceMissingError, match="clip-009999.tar"):
            adapter.locate_source(hot3d_record(), tmp_path)

    def test_hf_url_shape(self, tmp_path):
        adapter = get_adapter("HOT3D")
        items = adapter.download_items([hot3d_record()], tmp_path / "cache")
        assert len(items) == 1
        from egohoir_eval.datasets.download import HF_REVISION
        assert items[0].url == ("https://huggingface.co/datasets/"
                                f"bop-benchmark/hot3d/resolve/{HF_REVISION}/"
                                "train_aria/clip-009999.tar")


class TestHoi4dAdapter:
    def test_nonzero_window_cut_is_frame_exact(self, tmp_path):
        source_root = tmp_path / "src"
        make_hoi4d_tree(source_root, "ZY1/H1/C1/N1/S1/s01/T1", frames=20)
        adapter = get_adapter("HOI4D")
        record = hoi4d_record(frames=6, first=10)
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "video")
        assert count_decoded_frames(build.video_path) == 6
        # frame-exact within lossy re-encode tolerance: built frame i must be
        # pixel-close to source frame 10+i (NOT to its neighbors)
        source = source_root / "ZY1/H1/C1/N1/S1/s01/T1/align_rgb/image.mp4"
        built_gray = _decode_gray(build.video_path)
        source_gray = _decode_gray(source)
        for offset in range(6):
            right = _mean_abs_diff(built_gray[offset], source_gray[10 + offset])
            neighbor = _mean_abs_diff(built_gray[offset], source_gray[11 + offset])
            assert right < 2.0, f"frame {offset}: diff {right}"
            assert right < neighbor, \
                f"frame {offset} matches the wrong neighbor ({right} >= {neighbor})"

    def test_frames_mode_png(self, tmp_path):
        source_root = tmp_path / "src"
        make_hoi4d_tree(source_root, "ZY1/H1/C1/N1/S1/s01/T1", frames=6)
        adapter = get_adapter("HOI4D")
        record = hoi4d_record(frames=6, first=0)
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "frames")
        assert len(list(build.frames_path.glob("*.png"))) == 6

    def test_missing_stream_dir(self, tmp_path):
        adapter = get_adapter("HOI4D")
        with pytest.raises(SourceMissingError):
            adapter.locate_source(hoi4d_record(), tmp_path)

    def test_another_sequences_video_is_never_a_match(self, tmp_path):
        source_root = tmp_path / "src"
        make_hoi4d_tree(source_root, "ZY1/H1/C1/N1/S1/s01/T1", frames=20)
        adapter = get_adapter("HOI4D")
        other = replace(hoi4d_record(slice_id="hoi4d__T2"),
                        source_sequence="ZY1/H1/C1/N1/S1/s01/T2")
        with pytest.raises(SourceMissingError, match="s01/T2"):
            adapter.locate_source(other, source_root)

    def test_sequence_under_wrapper_directory_is_found(self, tmp_path):
        source_root = tmp_path / "src"
        make_hoi4d_tree(source_root / "HOI4D_release",
                        "ZY1/H1/C1/N1/S1/s01/T1", frames=20)
        adapter = get_adapter("HOI4D")
        handle = adapter.locate_source(hoi4d_record(), source_root)
        assert handle.path == (source_root / "HOI4D_release"
                               / "ZY1/H1/C1/N1/S1/s01/T1/align_rgb/image.mp4")


class TestH2oAdapter:
    def test_video_layout_with_v1_1_outer_dir(self, tmp_path):
        source_root = tmp_path / "src"
        make_h2o_tree(source_root, "1", "h1", "2", frames=10)
        adapter = get_adapter("H2O")
        record = h2o_record()
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "video")
        assert count_decoded_frames(build.video_path) == 6

    def test_frames_layout_without_outer_dir(self, tmp_path):
        source_root = tmp_path / "src"
        make_h2o_tree(source_root, "1", "h1", "2", frames=10,
                      as_frames=True, outer_v1_1=False)
        adapter = get_adapter("H2O")
        record = h2o_record()
        handle = adapter.locate_source(record, source_root)
        assert handle.kind == "frames_dir"
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "video")
        assert count_decoded_frames(build.video_path) == 6

    def test_bare_cam4_under_unrelated_root_is_never_a_match(self, tmp_path):
        source_root = tmp_path / "src"
        video = make_h2o_tree(source_root, "1", "h1", "2", frames=10,
                              outer_v1_1=False)
        unrelated = tmp_path / "unrelated"
        unrelated.mkdir()
        video.rename(unrelated / "cam4.mp4")
        adapter = get_adapter("H2O")
        with pytest.raises(SourceMissingError, match="subject1_ego/h1/2"):
            adapter.locate_source(h2o_record(), unrelated)

    def test_root_may_be_the_sequence_directory_itself(self, tmp_path):
        source_root = tmp_path / "src"
        make_h2o_tree(source_root, "1", "h1", "2", frames=10,
                      outer_v1_1=False)
        take_dir = source_root / "subject1_ego" / "h1" / "2"
        adapter = get_adapter("H2O")
        handle = adapter.locate_source(h2o_record(), take_dir)
        assert handle.path == take_dir / "cam4.mp4"
        other = replace(h2o_record(slice_id="h2o-other"),
                        source_sequence="subject1_ego/h1/3")
        with pytest.raises(SourceMissingError, match="subject1_ego/h1/3"):
            adapter.locate_source(other, take_dir)

    def test_manual_acquisition_only(self, tmp_path):
        adapter = get_adapter("H2O")
        assert adapter.auto_download is False
        items = adapter.download_items([h2o_record()], tmp_path)
        assert items and items[0].kind == "manual"
        assert "h2odataset.ethz.ch" in items[0].instructions

    def test_official_archive_layout_is_cam4_rgb(self, tmp_path):
        """The real subject{N}_ego_v1_1 archives carry no cam4.mp4: the
        stream is cam4/rgb/*.png next to rgb256 thumbnails and annotation
        modalities. Only cam4/rgb may be read."""
        source_root = tmp_path / "src"
        rgb = make_h2o_official_tree(source_root, "1", "h1", "2", frames=10)
        adapter = get_adapter("H2O")
        record = h2o_record()
        handle = adapter.locate_source(record, source_root)
        assert handle.kind == "frames_dir" and handle.path == rgb
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "video")
        stream = probe_video(build.video_path)
        assert count_decoded_frames(build.video_path) == 6
        assert (stream["width"], stream["height"]) == (32, 24)  # not the 16x12 thumbnails
        build = adapter.extract_clip(record, handle, clip_dir, "frames")
        assert sorted(p.name for p in build.frames_path.iterdir()) == \
            [f"{i:06d}.png" for i in range(6)]


class TestFphaAdapter:
    def test_videofiles_layout(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=10)
        adapter = get_adapter("FPHA")
        record = fpha_record()
        handle = adapter.locate_source(record, source_root)
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "video")
        assert count_decoded_frames(build.video_path) == 6

    def test_flat_layout_4digit(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=10,
                      layout="flat", padding=4)
        adapter = get_adapter("FPHA")
        handle = adapter.locate_source(fpha_record(), source_root)
        build = adapter.extract_clip(
            fpha_record(), handle, tmp_path / "out" / "clips" / "x", "frames")
        files = sorted(build.frames_path.iterdir())
        assert len(files) == 6
        # window 2..7 of color_0000..color_0009: exact members copied
        assert files[0].stat().st_size > 0

    def test_zip_archive_layout(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_zip(source_root, "Subject_1", "pour_milk", "9", frames=10)
        adapter = get_adapter("FPHA")
        record = fpha_record()
        handle = adapter.locate_source(record, source_root)
        assert handle.kind == "zip"
        clip_dir = tmp_path / "out" / "clips" / record.slice_id
        build = adapter.extract_clip(record, handle, clip_dir, "frames")
        assert len(list(build.frames_path.glob("*.jpeg"))) == 6

    def test_another_subjects_take_is_never_a_match(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=10)
        adapter = get_adapter("FPHA")
        other = replace(fpha_record(slice_id="fpha-s_2-pour-milk-9"),
                        source_sequence="Subject_2/pour_milk/9")
        with pytest.raises(SourceMissingError, match="Subject_2/pour_milk/9"):
            adapter.locate_source(other, source_root)

    def test_take_under_wrapper_directory_is_found(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_dir(source_root / "FPHA_release", "Subject_2", "pour_milk", "9",
                      frames=10)
        adapter = get_adapter("FPHA")
        record = replace(fpha_record(slice_id="fpha-s_2-pour-milk-9"),
                         source_sequence="Subject_2/pour_milk/9")
        handle = adapter.locate_source(record, source_root)
        assert handle.path == (source_root / "FPHA_release/Video_files"
                               / "Subject_2/pour_milk/9/color")

    def test_missing_frame_raises(self, tmp_path):
        source_root = tmp_path / "src"
        make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=5)
        adapter = get_adapter("FPHA")
        record = fpha_record()  # wants 2..7, only 0..4 exist
        handle = adapter.locate_source(record, source_root)
        with pytest.raises(ExtractionError, match="missing color_"):
            adapter.extract_clip(record, handle,
                                 tmp_path / "out" / "clips" / "x", "frames")

    def test_twin_slice_ids_same_take(self, tmp_path):
        # two slice ids may name one take; each builds into its own directory
        source_root = tmp_path / "src"
        make_fpha_dir(source_root, "Subject_1", "pour_liquid_soap", "3",
                      frames=10)
        adapter = get_adapter("FPHA")

        def twin(slice_id):
            return SliceRecord(
                slice_id=slice_id, dataset="FPHA", frame_count=10, fps=30,
                resolution="32x24", source_release="FPHA-annotations-v1_1",
                source_sequence="Subject_1/pour_liquid_soap/3",
                camera_stream="color", source_frame_ids="0-based:0..9",
                object_prompt="liquid_soap")

        for slice_id in ("fpha-s-1-pour-liquid-soap-3",
                         "fpha-s_1-pour-liquid-soap-3"):
            record = twin(slice_id)
            handle = adapter.locate_source(record, source_root)
            build = adapter.extract_clip(
                record, handle, tmp_path / "out" / "clips" / slice_id, "video")
            assert count_decoded_frames(build.video_path) == 10


def test_resolution_mismatch_detected(tmp_path):
    # build at 32x24 but declare 64x48: the adapter must fail closed
    source_root = tmp_path / "src"
    make_h2o_tree(source_root, "1", "h1", "2", frames=10)
    adapter = get_adapter("H2O")
    record = SliceRecord(
        slice_id="x", dataset="H2O", frame_count=6, fps=30, resolution="64x48",
        source_release="H2O-subject_ego_v1_1",
        source_sequence="subject1_ego/h1/2", camera_stream="cam4",
        source_frame_ids="0-based:2..7", object_prompt="book")
    handle = adapter.locate_source(record, source_root)
    with pytest.raises(ExtractionError, match="64x48"):
        adapter.extract_clip(record, handle, tmp_path / "out" / "clips" / "x",
                             "video")


def jpeg_gray_bytes(data: bytes):
    import subprocess
    import numpy as np
    out = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "image2pipe", "-c:v", "mjpeg",
         "-i", "-", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
        input=data, stdout=subprocess.PIPE, check=True)
    return np.frombuffer(out.stdout, dtype=np.uint8)


@needs_ffmpeg
def test_hot3d_video_mode_preserves_frame_order(tmp_path):
    """Regression: image-sequence encoding must not resample content.

    An output -r on a 25fps-default image2 input duplicates frames and
    truncates the tail while the decoded count still matches — so this
    check compares decoded built frame i against the SOURCE member i.
    """
    source_root = tmp_path / "src"
    make_hot3d_tar(source_root / "clip-009995.tar", "009995", frames=8)
    adapter = get_adapter("HOT3D")
    record = hot3d_record(slice_id="009995", frames=8)
    handle = adapter.locate_source(record, source_root)
    clip_dir = tmp_path / "out" / "clips" / record.slice_id
    build = adapter.extract_clip(record, handle, clip_dir, "video")

    built_gray = _decode_gray(build.video_path)
    with tarfile.open(source_root / "clip-009995.tar", "r:") as archive:
        for index in range(8):
            data = archive.extractfile(f"{index:06d}.image_214-1.jpg").read()
            reference = jpeg_gray_bytes(data)
            diff = _mean_abs_diff(built_gray[index], reference)
            assert diff < 3.0, f"frame {index}: built-vs-source diff {diff}"


@needs_ffmpeg
def test_fpha_video_mode_preserves_frame_order(tmp_path):
    source_root = tmp_path / "src"
    make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=10)
    adapter = get_adapter("FPHA")
    record = fpha_record()
    handle = adapter.locate_source(record, source_root)
    clip_dir = tmp_path / "out" / "clips" / record.slice_id
    build = adapter.extract_clip(record, handle, clip_dir, "video")

    built_gray = _decode_gray(build.video_path)
    color_dir = source_root / "Video_files" / "Subject_1" / "pour_milk" / "9" / "color"
    for local_index, frame_id in enumerate(range(2, 8)):
        reference = jpeg_gray_bytes(
            (color_dir / f"color_{frame_id:06d}.jpeg").read_bytes())
        diff = _mean_abs_diff(built_gray[local_index], reference)
        assert diff < 3.0, f"local {local_index}: diff {diff}"


# ==========================================================================
# download layer (local HTTP server; no external network)
# ==========================================================================

class _RangeServer(http.server.SimpleHTTPRequestHandler):
    """Static file server with Range support and a controllable prefix cut."""

    trim_bytes = 0  # serve only the first N bytes (simulate interruption)
    _serving_dir = "."

    def translate_path(self, path):
        import urllib.parse
        path = path.split("?", 1)[0].split("#", 1)[0]
        name = urllib.parse.unquote(path).lstrip("/")
        return str(Path(self._serving_dir) / name)

    def do_GET(self):  # noqa: N802
        path = Path(self.translate_path(self.path))
        if not path.is_file():
            self.send_error(404)
            return
        data = path.read_bytes()
        if self.trim_bytes:
            data = data[:self.trim_bytes]
        start = 0
        status = 200
        header_range = self.headers.get("Range")
        if header_range and not self.trim_bytes:
            start = int(header_range.replace("bytes=", "").split("-")[0])
            status = 206
            self.send_response(206)
            self.send_header("Content-Range",
                             f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            self.send_response(status)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(data) - start))
        self.end_headers()
        self.wfile.write(data[start:])

    def log_message(self, *args):  # silence
        pass


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.05)
    serving = tmp_path / "serving"
    serving.mkdir()
    payload = serving / "clip-000001.tar"
    payload.write_bytes(bytes(range(256)) * 512)  # 128 KiB, non-trivial
    handler = type("Server", (_RangeServer,), {"_serving_dir": str(serving)})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/clip-000001.tar", payload, handler
    httpd.shutdown()


def _item(url, dest, sha256=None, size=None):
    from egohoir_eval.datasets.download import UrlItem
    return UrlItem(key="clip-000001.tar", url=url,
                   dest=dest, sha256=sha256, size=size)


def test_fetch_verifies_sha256(server, tmp_path):
    url, payload, _ = server
    dest = tmp_path / "cache" / "clip-000001.tar"
    from egohoir_eval.datasets.download import fetch_with_resume
    fetch_with_resume(url, dest, expected_size=payload.stat().st_size,
                      sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    assert dest.read_bytes() == payload.read_bytes()
    assert not dest.with_name(dest.name + ".part").exists()


def test_fetch_rejects_wrong_sha256(server, tmp_path):
    from egohoir_eval.datasets.download import DownloadError, fetch_with_resume
    url, payload, _ = server
    dest = tmp_path / "cache" / "clip-000001.tar"
    with pytest.raises(DownloadError, match="sha256 mismatch"):
        fetch_with_resume(url, dest, sha256="0" * 64)
    # failed verification must not leave a finalized-looking file behind
    assert not dest.is_file()


def test_fetch_resumes_from_part_file(server, tmp_path):
    from egohoir_eval.datasets.download import fetch_with_resume
    url, payload, handler = server
    dest = tmp_path / "cache" / "clip-000001.tar"
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    full = payload.read_bytes()
    part.write_bytes(full[:40_000])  # earlier interrupted attempt
    fetch_with_resume(url, dest, expected_size=len(full),
                      sha256=hashlib.sha256(full).hexdigest())
    assert dest.read_bytes() == full
    assert not part.exists()


def test_fetch_retries_after_short_read(server, tmp_path, monkeypatch):
    from egohoir_eval.datasets.download import DownloadError, fetch_with_resume
    url, payload, handler = server
    handler.trim_bytes = 50_000  # every response is truncated
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.0)
    dest = tmp_path / "cache" / "clip-000001.tar"
    with pytest.raises(DownloadError):
        fetch_with_resume(url, dest, expected_size=payload.stat().st_size)
    assert not dest.is_file()


class _RedirectServer(_RangeServer):
    """Range server that also redirects named paths and records every request.

    Set per server: ``label`` (which server), ``redirects`` (path -> Location),
    ``seen`` (the list each request is appended to: label, path, Authorization,
    Range), ``status`` (a fixed error status instead of serving).
    """

    label = "server"
    redirects = {}
    seen = None
    status = 200

    def do_GET(self):  # noqa: N802
        if self.seen is not None:
            self.seen.append((self.label, self.path, self.headers.get("Authorization"),
                              self.headers.get("Range")))
        if self.status != 200:
            self.send_error(self.status)
            return
        target = self.redirects.get(self.path)
        if target is not None:
            self.send_response(302)
            self.send_header("Location", target)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        super().do_GET()


def _redirect_server(serving, label, seen, status=200):
    serving.mkdir(parents=True, exist_ok=True)
    handler = type("Server", (_RedirectServer,), {"_serving_dir": str(serving), "label": label,
                                                  "redirects": {}, "seen": seen, "status": status})
    httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}"


FAKE_TOKEN = "hf_FAKE"   # fictitious; deliberately too short to look like a real token


@pytest.fixture()
def hub_and_cdn(tmp_path, monkeypatch):
    """Two origins on loopback: a "hub" that redirects to its own paths and to a second server."""
    from types import SimpleNamespace
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.0)
    payload = bytes(range(256)) * 512
    seen = []
    hub, hub_base = _redirect_server(tmp_path / "hub", "hub", seen)
    cdn, cdn_base = _redirect_server(tmp_path / "cdn", "cdn", seen)
    for serving in (tmp_path / "hub", tmp_path / "cdn"):
        (serving / "clip-000001.tar").write_bytes(payload)
    hub.RequestHandlerClass.redirects = {"/cross.tar": f"{cdn_base}/clip-000001.tar",
                                         "/same.tar": "/clip-000001.tar"}
    yield SimpleNamespace(hub=hub, hub_base=hub_base, cdn=cdn, cdn_base=cdn_base,
                          payload=payload, seen=seen)
    for httpd in (hub, cdn):
        httpd.shutdown()


def test_token_is_sent_only_to_the_hub_origin(hub_and_cdn, tmp_path, monkeypatch):
    """A token is attached to a request only when its URL is the credentialed origin."""
    from egohoir_eval.datasets import download
    monkeypatch.setattr(download, "CREDENTIAL_ORIGINS", frozenset({download._origin(hub_and_cdn.hub_base)}))
    download.fetch_with_resume(hub_and_cdn.hub_base + "/clip-000001.tar", tmp_path / "hub.tar",
                               token=FAKE_TOKEN)
    download.fetch_with_resume(hub_and_cdn.cdn_base + "/clip-000001.tar", tmp_path / "cdn.tar",
                               token=FAKE_TOKEN)
    assert [(label, auth) for label, _, auth, _ in hub_and_cdn.seen] == [
        ("hub", "Bearer " + FAKE_TOKEN), ("cdn", None)]


def test_same_origin_redirect_keeps_the_credential(hub_and_cdn, tmp_path, monkeypatch):
    from egohoir_eval.datasets import download
    monkeypatch.setattr(download, "CREDENTIAL_ORIGINS", frozenset({download._origin(hub_and_cdn.hub_base)}))
    dest = tmp_path / "cache" / "clip-000001.tar"
    download.fetch_with_resume(hub_and_cdn.hub_base + "/same.tar", dest, token=FAKE_TOKEN,
                               sha256=hashlib.sha256(hub_and_cdn.payload).hexdigest())
    assert dest.read_bytes() == hub_and_cdn.payload
    assert [(label, path, auth) for label, path, auth, _ in hub_and_cdn.seen] == [
        ("hub", "/same.tar", "Bearer " + FAKE_TOKEN),
        ("hub", "/clip-000001.tar", "Bearer " + FAKE_TOKEN)]


def test_cross_origin_redirect_drops_the_credential(hub_and_cdn, tmp_path, monkeypatch):
    """The download still completes; the other origin never sees the token."""
    from egohoir_eval.datasets import download
    monkeypatch.setattr(download, "CREDENTIAL_ORIGINS", frozenset({download._origin(hub_and_cdn.hub_base)}))
    dest = tmp_path / "cache" / "clip-000001.tar"
    download.fetch_with_resume(hub_and_cdn.hub_base + "/cross.tar", dest, token=FAKE_TOKEN,
                               sha256=hashlib.sha256(hub_and_cdn.payload).hexdigest())
    assert dest.read_bytes() == hub_and_cdn.payload
    assert hub_and_cdn.seen == [("hub", "/cross.tar", "Bearer " + FAKE_TOKEN, None),
                                ("cdn", "/clip-000001.tar", None, None)]


def test_authenticated_download_resumes_through_the_redirect(hub_and_cdn, tmp_path, monkeypatch):
    """Range resume works across the redirect; the Range header travels, the token does not."""
    from egohoir_eval.datasets import download
    monkeypatch.setattr(download, "CREDENTIAL_ORIGINS", frozenset({download._origin(hub_and_cdn.hub_base)}))
    dest = tmp_path / "cache" / "clip-000001.tar"
    part = dest.with_name(dest.name + ".part")
    part.parent.mkdir(parents=True)
    part.write_bytes(hub_and_cdn.payload[:40_000])   # an earlier interrupted attempt
    download.fetch_with_resume(hub_and_cdn.hub_base + "/cross.tar", dest, token=FAKE_TOKEN,
                               expected_size=len(hub_and_cdn.payload),
                               sha256=hashlib.sha256(hub_and_cdn.payload).hexdigest())
    assert dest.read_bytes() == hub_and_cdn.payload
    assert not part.exists()
    assert hub_and_cdn.seen == [("hub", "/cross.tar", "Bearer " + FAKE_TOKEN, "bytes=40000-"),
                                ("cdn", "/clip-000001.tar", None, "bytes=40000-")]


def test_token_never_reaches_errors_or_plan_notes(tmp_path, monkeypatch):
    """A refused authenticated download: the failure is reported, the token is not."""
    from egohoir_eval.datasets import download
    from egohoir_eval.datasets.download import UrlItem
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(download, "hf_paths_info", offline)   # no network: the plan runs without metadata
    seen = []
    httpd, base = _redirect_server(tmp_path / "refusing", "refusing", seen, status=401)
    try:
        monkeypatch.setattr(download, "CREDENTIAL_ORIGINS", frozenset({download._origin(base)}))
        dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
        with pytest.raises(download.DownloadError) as raised:
            download.fetch_with_resume(base + "/clip-000001.tar", dest, token=FAKE_TOKEN, retries=2)
        assert "401" in str(raised.value)
        assert FAKE_TOKEN not in str(raised.value)
        item = UrlItem(key="clip-000001.tar", url=base + "/clip-000001.tar", dest=dest)
        lines = []
        download.execute_plan([item], token=FAKE_TOKEN, log=lines.append)
        assert item.status == "failed"
        assert all(FAKE_TOKEN not in text for text in [item.error, *item.notes, *lines])
        # every attempt did carry the token to the origin it belongs to
        assert {auth for _, _, auth, _ in seen} == {"Bearer " + FAKE_TOKEN}
    finally:
        httpd.shutdown()


def offline(*args, **kwargs):
    from egohoir_eval.datasets.download import DownloadError
    raise DownloadError("metadata unavailable (offline)")


def test_item_is_cached_detection(server, tmp_path):
    """A finished file in the cache is recognised by the size the hub publishes for it: its
    sha256 was checked when it was fetched and is not computed again on a later run."""
    from egohoir_eval.datasets.download import item_is_cached
    url, payload, _ = server
    dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
    item = _item(url, dest, sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),
                 size=payload.stat().st_size)
    assert not item_is_cached(item)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"wrong content")             # another size than the hub publishes
    assert not item_is_cached(item)
    shutil.copyfile(payload, dest)
    assert item_is_cached(item)


def test_cached_file_without_a_published_size_is_not_claimed_cached(server, tmp_path):
    """No published size to compare with: the local file is present, but it is not cached."""
    from egohoir_eval.datasets.download import cache_state, item_is_cached
    url, payload, _ = server
    dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
    item = _item(url, dest, sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    dest.parent.mkdir(parents=True)
    shutil.copyfile(payload, dest)
    assert cache_state(item) == "unknown"
    assert not item_is_cached(item)


def test_execute_plan_marks_download_and_cache(server, tmp_path, monkeypatch):
    from egohoir_eval.datasets.download import execute_plan
    url, payload, _ = server
    dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
    item = _item(url, dest, sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),
                 size=payload.stat().st_size)
    execute_plan([item])
    assert item.status == "downloaded"
    execute_plan([item])  # second run: served from cache
    assert item.status == "cached"


def test_execute_plan_continues_past_failures(server, tmp_path, monkeypatch):
    from egohoir_eval.datasets.download import UrlItem, execute_plan
    url, payload, _ = server
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.0)
    good = _item(url, tmp_path / "cache" / "train_aria" / "clip-000001.tar",
                 sha256=hashlib.sha256(payload.read_bytes()).hexdigest())
    bad = UrlItem(key="clip-000002.tar",                   url=url + "/missing.tar",
                  dest=tmp_path / "cache" / "train_aria" / "clip-000002.tar")
    execute_plan([bad, good])
    assert bad.status == "failed" and bad.error
    assert good.status == "downloaded"


def _no_hub_metadata(monkeypatch):
    import egohoir_eval.datasets.download as download

    def offline(*args, **kwargs):
        raise download.DownloadError("HF paths-info unavailable: offline")

    monkeypatch.setattr(download, "hf_paths_info", offline)


def test_execute_plan_stops_on_a_storage_error(server, tmp_path, monkeypatch):
    """A full disk is neither retried nor skipped file by file: the plan
    stops with one explicit line and the files not reached say so."""
    import egohoir_eval.datasets.download as download
    from egohoir_eval.datasets.download import execute_plan
    url, payload, _ = server
    _no_hub_metadata(monkeypatch)
    items = [download.UrlItem(key=f"clip-{number:06d}.tar",                               url=url, dest=tmp_path / "cache" / "train_aria"
                              / f"clip-{number:06d}.tar")
             for number in (1, 2, 3)]
    real_fetch = download.fetch_with_resume

    def full_disk(item_url, dest, **kwargs):
        if dest.name == "clip-000002.tar":
            raise download.StorageError(
                "cannot write clip-000002.tar.part: No space left on device")
        return real_fetch(item_url, dest, **kwargs)

    monkeypatch.setattr(download, "fetch_with_resume", full_disk)
    lines: list[str] = []
    execute_plan(items, log=lines.append)
    assert [item.status for item in items] == ["downloaded", "failed", "failed"]
    assert "No space left on device" in items[1].error
    assert "not attempted" in items[2].error
    assert sum("STOPPED at clip-000002.tar" in line for line in lines) == 1
    assert not any("FAILED clip-000003" in line for line in lines)
    assert any(line.startswith("[download] 1/3 clip-000001.tar: downloading")
               for line in lines)
    assert any(line.startswith("[download] 3 files: 1 downloaded")
               and line.endswith("2 failed") for line in lines)


def test_write_error_surfaces_as_a_clean_message(server, tmp_path):
    """The real thing: the OS refusing a write (a file-size limit here, a
    full disk in the wild) must end in a status and a sentence, not a
    traceback, and the partial file stays for the resume."""
    import subprocess
    import sys
    url, payload, _ = server
    dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
    dest.parent.mkdir(parents=True)
    limit_blocks = max(1, payload.stat().st_size // 4096)   # about a third of the file
    script = (
        "import json, sys\n"
        "from pathlib import Path\n"
        "import egohoir_eval.datasets.download as download\n"
        "download.hf_paths_info = lambda *a, **k: (_ for _ in ()).throw("
        "download.DownloadError('offline'))\n"
        "item = download.UrlItem(key='clip-000001.tar', "
        "url=sys.argv[1], dest=Path(sys.argv[2]))\n"
        "download.execute_plan([item], log=lambda message: print(message, flush=True))\n"
        "print('RESULT ' + json.dumps({'status': item.status, 'error': item.error}))\n")
    proc = subprocess.run(
        ["bash", "-c", f'ulimit -f {limit_blocks}; exec "$0" -c "$1" "$2" "$3"',
         sys.executable, script, url, str(dest)],
        cwd=str(ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert "Traceback" not in proc.stderr
    result = json.loads(next(line for line in proc.stdout.splitlines()
                             if line.startswith("RESULT "))[len("RESULT "):])
    assert result["status"] == "failed"
    assert "cannot write clip-000001.tar.part" in result["error"]
    assert "free space and re-run the same command" in result["error"]
    assert dest.with_name(dest.name + ".part").is_file()


@needs_ffmpeg
def test_prepare_reports_a_clip_write_error_without_crashing(workspace, capsys):
    """A clips directory that cannot be written: every clip is reported
    EXTRACTION_FAILED with the reason, the report is still written."""
    import os
    if os.geteuid() == 0:
        pytest.skip("permission bits do not apply to root")
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    (output / "clips").mkdir(parents=True)
    (output / "clips").chmod(0o500)
    try:
        code = prepare_mod.main([
            "--manifest", str(manifest), "--relaxed-manifest",
            "--sources-json", str(sources_map), "--output", str(output)])
    finally:
        (output / "clips").chmod(0o700)
    assert code == 1
    report = json.loads((output / "preparation_report.json").read_text())
    assert report["status"] == "incomplete" and report["built_clips"] == 0
    notes = [entry.get("note", "") for entry in report["slices"]]
    assert notes and all("I/O error while writing" in note for note in notes), notes
    assert "Traceback" not in capsys.readouterr().err


@needs_ffmpeg
def test_prepare_prints_build_progress(workspace, capsys, monkeypatch):
    tmp_path, manifest, sources_map = workspace
    monkeypatch.setattr("egohoir_eval.datasets.prepare.PROGRESS_EVERY", 1)
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest",
        "--sources-json", str(sources_map),
        "--output", str(tmp_path / "egohoir-data")])
    assert code == 0
    out = capsys.readouterr().out
    assert "[HOT3D] 1/2 clips processed, 1 valid" in out
    assert "[HOT3D] 2/2 clips processed, 2 valid" in out


def test_progress_lines_are_flushed(monkeypatch):
    """A redirected log (`nohup … > log`) must show progress while it
    happens, not when the block buffer fills."""
    import egohoir_eval.datasets.prepare as prepare_module

    class Output:
        def __init__(self):
            self.flushed = 0

        def write(self, text):
            return len(text)

        def flush(self):
            self.flushed += 1

    output = Output()
    monkeypatch.setattr("sys.stdout", output)
    prepare_module.log_to_stdout("[HOT3D] 25/281 clips processed, 25 valid")
    assert output.flushed == 1


# ======================================================================
# from tests/test_pipeline.py
# ======================================================================

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from egohoir_eval.datasets import prepare as prepare_mod
from egohoir_eval.datasets import verify as verify_mod
from egohoir_eval.datasets.manifest import (
    DEFAULT_MANIFEST_PATH, EXPECTED_PER_DATASET, EXPECTED_TOTAL,
    EXPECTED_TOTAL_FRAMES, load_source_manifest,
)
from tests.fixtures import (
    make_fpha_dir, make_h2o_tree, make_hoi4d_tree, make_hot3d_tar,
    synthetic_manifest,
)
from egohoir_eval.tools.validate_predictions import load_manifest, validate

ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = ROOT / "src" / "egohoir_eval" / "datasets"

needs_ffmpeg = pytest.mark.skipif(
    not shutil.which("ffmpeg") and not os.environ.get("EGOHOIR_REQUIRE_FFMPEG"),
    reason="ffmpeg not available")

RES = "32x24"


def _rows():
    return [
        # HOT3D: two slices from the same sequence (the duplicate-window case)
        dict(slice_id="001997", dataset="HOT3D", frame_count=6, fps=30,
             resolution=RES, source_release="HOT3D-Aria",
             source_sequence="P0002_test", camera_stream="214-1",
             source_frame_ids="0-based:0..5", object_prompt="carton_oj"),
        dict(slice_id="001998", dataset="HOT3D", frame_count=6, fps=30,
             resolution=RES, source_release="HOT3D-Aria",
             source_sequence="P0002_test", camera_stream="214-1",
             source_frame_ids="0-based:0..5", object_prompt="carton_oj"),
        # HOI4D: non-zero window start
        dict(slice_id="hoi4d__T1", dataset="HOI4D", frame_count=4, fps=15,
             resolution=RES, source_release="HOI4D_release",
             source_sequence="ZY1/H1/C1/N1/S1/s01/T1", camera_stream="camera1",
             source_frame_ids="0-based:2..5", object_prompt="mug"),
        # H2O
        dict(slice_id="h2o-s1-h1-2-id01-f000000-f000005", dataset="H2O",
             frame_count=6, fps=30, resolution=RES,
             source_release="H2O-subject_ego_v1_1",
             source_sequence="subject1_ego/h1/2", camera_stream="cam4",
             source_frame_ids="0-based:0..5", object_prompt="book"),
        # FPHA: two ids naming one take (each must build on its own)
        dict(slice_id="fpha-s-1-pour-liquid-soap-3", dataset="FPHA",
             frame_count=6, fps=30, resolution=RES,
             source_release="FPHA-annotations-v1_1",
             source_sequence="Subject_1/pour_liquid_soap/3",
             camera_stream="color", source_frame_ids="0-based:0..5",
             object_prompt="liquid_soap"),
        dict(slice_id="fpha-s_1-pour-liquid-soap-3", dataset="FPHA",
             frame_count=6, fps=30, resolution=RES,
             source_release="FPHA-annotations-v1_1",
             source_sequence="Subject_1/pour_liquid_soap/3",
             camera_stream="color", source_frame_ids="0-based:0..5",
             object_prompt="liquid_soap"),
    ]


def _sources(tmp_path: Path):
    sources = tmp_path / "sources"
    for slice_id in ("001997", "001998"):
        make_hot3d_tar(sources / "hot3d" / "train_aria" / f"clip-{slice_id}.tar",
                       slice_id, frames=6)
    make_hoi4d_tree(sources / "hoi4d", "ZY1/H1/C1/N1/S1/s01/T1", frames=6)
    make_h2o_tree(sources / "h2o", "1", "h1", "2", frames=6)
    make_fpha_dir(sources / "fpha", "Subject_1", "pour_liquid_soap", "3",
                  frames=6)
    return sources


@pytest.fixture()
def workspace(tmp_path):
    manifest = synthetic_manifest(tmp_path, _rows())
    sources = _sources(tmp_path)
    sources_map = tmp_path / "sources.json"
    sources_map.write_text(json.dumps({
        "hot3d": str(sources / "hot3d"),
        "hoi4d": str(sources / "hoi4d"),
        "h2o": str(sources / "h2o"),
        "fpha": str(sources / "fpha"),
    }), encoding="utf-8")
    return tmp_path, manifest, sources_map


@needs_ffmpeg
def test_prepare_plan_lists_datasets_and_media(workspace, capsys):
    tmp_path, manifest, sources_map = workspace
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest", "--plan",
        "--sources-json", str(sources_map)])
    assert code == 0
    out = capsys.readouterr().out
    for token in ("HOT3D", "HOI4D", "H2O", "FPHA", "6 clips",
                  "MANUAL", "automatic"):
        assert token in out
    from egohoir_eval.datasets.manifest import EXPECTED_TOTAL_FRAMES
    assert str(EXPECTED_TOTAL_FRAMES) not in out      # the frame total is not printed


@needs_ffmpeg
def test_prepare_plan_counts_a_verified_cache(workspace, monkeypatch, capsys):
    """A cache the build would reuse must not be reported as "to fetch"."""
    from egohoir_eval.datasets import download
    _, manifest, _ = workspace
    empty = ["--manifest", str(manifest), "--relaxed-manifest",
             "--plan", "--cache-dir", str(workspace[0] / "no-cache")]
    calls = []

    def hub(repo, paths, token=None, timeout=30.0,
            revision=download.HF_REVISION):
        calls.append(list(paths))
        return {path: digests[path] for path in paths}

    monkeypatch.setattr(download, "hf_paths_info", hub)
    assert prepare_mod.main(empty) == 0
    assert calls == []                       # nothing local: nothing asked
    assert "(0 cached, 2 to fetch)" in capsys.readouterr().out

    cache = workspace[0] / "cache"
    digests = {}
    for slice_id in ("001997", "001998"):
        source = (workspace[0] / "sources" / "hot3d" / "train_aria"
                  / f"clip-{slice_id}.tar")
        dest = cache / "train_aria" / source.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        digests[f"train_aria/{source.name}"] = {
            "size": dest.stat().st_size,
            "sha256": hashlib.sha256(dest.read_bytes()).hexdigest()}
    plan = empty[:-1] + [str(cache)]
    assert prepare_mod.main(plan) == 0
    out = capsys.readouterr().out
    assert "(2 cached, 0 to fetch)" in out
    assert calls == [sorted(digests)]        # one batched metadata request

    # hub metadata unavailable: present files are reported, never counted
    def unreachable(*args, **kwargs):
        raise download.DownloadError("HF paths-info unavailable: offline")

    monkeypatch.setattr(download, "hf_paths_info", unreachable)
    assert prepare_mod.main(plan) == 0
    out = capsys.readouterr().out
    assert "(0 cached, 2 to fetch)" in out
    assert "2 file(s) already in the cache could not be verified" in out


@needs_ffmpeg
def test_prepare_builds_all_and_writes_native_manifest(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest",
        "--sources-json", str(sources_map), "--output", str(output)])
    assert code == 0
    rows = [json.loads(line) for line
            in (output / "native_manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 6
    expected_frames = {row["slice_id"]: row["frame_count"] for row in _rows()}
    assert {row["clip_id"] for row in rows} == set(expected_frames)
    for row in rows:
        assert row["frames"] == expected_frames[row["clip_id"]]
        assert row["object_prompt"]
    report = json.loads((output / "preparation_report.json").read_text())
    assert report["status"] == "complete"
    assert report["built_clips"] == 6
    # both ids of the shared take built, each into its own clip directory
    for slice_id in ("fpha-s-1-pour-liquid-soap-3", "fpha-s_1-pour-liquid-soap-3"):
        assert (output / "clips" / slice_id / "video.mp4").is_file()


@needs_ffmpeg
def test_prepare_is_idempotent_and_skips_completed(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    common = ["--manifest", str(manifest), "--relaxed-manifest",
              "--sources-json", str(sources_map), "--output", str(output)]
    assert prepare_mod.main(common) == 0
    first = {p.name: p.stat().st_mtime_ns
             for p in (output / "clips").glob("*/video.mp4")}
    assert prepare_mod.main(common) == 0  # second run: all skipped
    second = {p.name: p.stat().st_mtime_ns
              for p in (output / "clips").glob("*/video.mp4")}
    assert first == second


@needs_ffmpeg
def test_prepare_continues_after_interrupted_build(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    # simulate an interrupted build: one clip dir without a marker
    orphan = output / "clips" / "001997"
    orphan.mkdir(parents=True)
    (orphan / "video.mp4").write_bytes(b"partial garbage")
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest",
        "--sources-json", str(sources_map), "--output", str(output)])
    assert code == 0
    # the orphan was rebuilt, not trusted
    from egohoir_eval.datasets.adapters.base import count_decoded_frames
    assert count_decoded_frames(output / "clips" / "001997" / "video.mp4") == 6


@needs_ffmpeg
def test_partial_build_reports_access_required_and_continues(workspace):
    tmp_path, manifest, sources_map = workspace
    payload = json.loads(sources_map.read_text())
    payload.pop("h2o")  # H2O acquired manually; not provided here
    partial_map = tmp_path / "partial.json"
    partial_map.write_text(json.dumps(payload), encoding="utf-8")
    output = tmp_path / "egohoir-data"
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest",
        "--sources-json", str(partial_map), "--output", str(output)])
    assert code == 1  # incomplete, but a report exists and others built
    report = json.loads((output / "preparation_report.json").read_text())
    assert report["status"] == "incomplete"
    assert report["status_counts"]["ACCESS_REQUIRED"] == 1
    assert report["built_clips"] == 5


@needs_ffmpeg
def test_sources_dir_convention(tmp_path, monkeypatch):
    """./sources/<dataset>/ is picked up with no flags at all."""
    monkeypatch.chdir(tmp_path)
    make_hoi4d_tree(tmp_path / "sources" / "hoi4d",
                    "ZY1/H1/C1/N1/S1/s01/T1", frames=6)
    manifest = synthetic_manifest(tmp_path, [
        dict(slice_id="hoi4d__T1", dataset="HOI4D", frame_count=6, fps=15,
             resolution=RES, source_release="HOI4D_release",
             source_sequence="ZY1/H1/C1/N1/S1/s01/T1", camera_stream="camera1",
             source_frame_ids="0-based:0..5", object_prompt="mug")])
    code = prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                             "--dataset", "hoi4d", "--output", "out"])
    assert code == 0
    assert (tmp_path / "out" / "clips" / "hoi4d__T1" / "video.mp4").is_file()


@needs_ffmpeg
def test_verify_full_and_subset(workspace, capsys):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--sources-json", str(sources_map), "--output", str(output)])
    assert verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"]) == 0
    report = json.loads((output / "verification_report.json").read_text())
    assert report["status"] == "complete"
    assert report["verified_clips"] == 6
    assert report["manifest_digest"]  # provenance of the roster itself

    # subset verification: hot3d only
    assert verify_mod.main([
        "--root", str(output), "--manifest", str(manifest),
        "--relaxed-manifest", "--dataset", "hot3d",
        "--report", str(tmp_path / "subset.json")]) == 0
    subset = json.loads((tmp_path / "subset.json").read_text())
    assert subset["status"] == "complete_subset"
    assert subset["scope_note"]
    assert "subset verification passed" in capsys.readouterr().out

    # one clip of the subset not built, and not listed as built
    shutil.rmtree(output / "clips" / "001998")
    native = output / "native_manifest.jsonl"
    native.write_text("".join(line for line in native.read_text(encoding="utf-8").splitlines(keepends=True)
                              if json.loads(line)["clip_id"] != "001998"), encoding="utf-8")
    assert verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest", "--dataset", "hot3d"]) == 1
    out = capsys.readouterr().out
    assert "partial_dataset: 1/2 clips VALID" in out
    assert "subset verification passed" not in out


@needs_ffmpeg
def test_verify_detects_tampering(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--sources-json", str(sources_map), "--output", str(output)])
    # drop one clip entirely
    shutil.rmtree(output / "clips" / "hoi4d__T1")
    # corrupt another: replace the video with an undecodable file
    (output / "clips" / "001998" / "video.mp4").write_bytes(b"not a video")
    code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"])
    assert code == 1
    report = json.loads((output / "verification_report.json").read_text())
    assert report["status"] == "incomplete"
    assert report["missing_clips"] == ["hoi4d__T1"]
    assert "001998" in report["invalid_clips"]
    statuses = report["status_counts"]
    assert statuses.get("VALID") == 4
    assert statuses.get("INVALID_VIDEO") == 1
    assert statuses.get("MISSING") == 1


@needs_ffmpeg
def test_verify_flags_extra_clip_directories(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--sources-json", str(sources_map), "--output", str(output)])
    (output / "clips" / "unknown-slice").mkdir()
    code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"])
    assert code == 1
    report = json.loads((output / "verification_report.json").read_text())
    assert report["extra_clip_directories"] == ["unknown-slice"]


@needs_ffmpeg
def test_prepare_single_dataset_with_source_root(workspace):
    tmp_path, manifest, _ = workspace
    output = tmp_path / "hot3d-only"
    code = prepare_mod.main([
        "--manifest", str(manifest), "--relaxed-manifest",
        "--dataset", "hot3d",
        "--source-root", str(tmp_path / "sources" / "hot3d"),
        "--output", str(output)])
    assert code == 0
    rows = [json.loads(line) for line
            in (output / "native_manifest.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert all(row["dataset"] == "HOT3D" for row in rows)


# ==========================================================================
# evaluation-toolkit compatibility
# ==========================================================================

def test_frozen_tsv_loads_in_validator():
    records = load_manifest(DEFAULT_MANIFEST_PATH)
    assert len(records) == 522
    by_id = {record["clip_id"]: record for record in records}
    # the audited FPHA rows carry the window (150), not the GT timeline
    assert by_id["fpha-s_1-pour-milk-1"]["frames"] == 150
    assert by_id["fpha-s-1-pour-milk-2"]["frames"] == 150


def test_every_published_window_is_at_most_150_frames():
    """No published clip is longer than the 150-frame window. The milk take
    `fpha-s-1-pour-milk-2` has 160 color frames on disk; it is published as
    its first 150 (`0-based:0..149`), like every other window."""
    from egohoir_eval.datasets.manifest import EXPECTED_TOTAL_FRAMES
    records = load_source_manifest()
    assert max(r.frame_count for r in records) == 150
    milk = next(r for r in records if r.slice_id == "fpha-s-1-pour-milk-2")
    assert (milk.frame_count, milk.source_frame_ids) == (150, "0-based:0..149")
    for record in records:
        first, last = (int(v) for v in
                       record.source_frame_ids.split(":", 1)[1].split(".."))
        assert last - first + 1 == record.frame_count
    assert sum(r.frame_count for r in records) == EXPECTED_TOTAL_FRAMES


def _hand_prediction(frames: int) -> dict:
    return {
        "hand_joints": np.zeros((frames, 2, 21, 3), dtype=np.float64),
        "hand_valid": np.ones((frames, 2), dtype=bool),
    }


def test_validator_accepts_predictions_against_frozen_manifest(tmp_path):
    records = load_source_manifest()
    targets = [next(r for r in records if r.slice_id == "001878"),
               next(r for r in records if r.slice_id == "fpha-s_1-pour-milk-1"),
               next(r for r in records if r.slice_id == "hoi4d__H1_C12_N39_S165_s04_T1")]
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    for record in targets:
        np.savez(predictions / f"{record.slice_id}.npz",
                 **_hand_prediction(record.frame_count))
    report = validate(predictions, DEFAULT_MANIFEST_PATH,
                      "egohoir-v1-native-hand")
    assert report["status"] == "PASS", report["invalid"]
    assert report["counts"]["valid"] == 3
    assert report["counts"]["missing"] == 519  # legal missing, listed


def test_validator_frame_counts_use_window_semantics(tmp_path):
    """A 150-frame prediction for the audited surplus take must be VALID.

    This is the regression test for the frame-count freeze decision: the
    participant timeline is the RGB window, not the annotation timeline.
    """
    records = {r.slice_id: r for r in load_source_manifest()}
    record = records["fpha-s_2-pour-milk-1"]  # GT timeline 219, window 150
    assert record.frame_count == 150
    predictions = tmp_path / "predictions"
    predictions.mkdir()
    np.savez(predictions / f"{record.slice_id}.npz",
             **_hand_prediction(150))
    report = validate(predictions, DEFAULT_MANIFEST_PATH, None)
    valid = [entry for entry in report["valid"]
             if entry["clip_id"] == record.slice_id]
    assert valid and valid[0]["frames"] == 150


def test_native_manifest_jsonl_loads_in_validator(tmp_path):
    """prepare.py's native_manifest.jsonl rides the loader's JSONL branch."""
    rows = [
        {"clip_id": "a", "frames": 4, "dataset": "HOT3D",
         "video_path": "clips/a/video.mp4"},
        {"clip_id": "b", "frames": 6, "dataset": "FPHA",
         "video_path": "clips/b/video.mp4"},
    ]
    path = tmp_path / "native_manifest.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n",
                    encoding="utf-8")
    records = load_manifest(path)
    assert [(r["clip_id"], r["frames"]) for r in records] == [("a", 4), ("b", 6)]


def test_slice_id_and_clip_id_are_one_identity():
    """No second roster: the validator's clip_id IS the manifest slice_id."""
    tsv_records = {record["clip_id"] for record
                   in load_manifest(DEFAULT_MANIFEST_PATH)}
    loader_records = {record.slice_id for record in load_source_manifest()}
    assert tsv_records == loader_records


def test_synthetic_manifest_roundtrip(tmp_path):
    """Engineering path: relaxed loading of a synthetic manifest works
    through the same TSV format the validator reads."""
    path = synthetic_manifest(tmp_path, [
        dict(slice_id="demo", dataset="HOT3D", frame_count=2, fps=30,
             resolution="32x24", source_release="HOT3D-Aria",
             source_sequence="P_test", camera_stream="214-1",
             source_frame_ids="0-based:0..1", object_prompt="bowl")])
    validator_records = load_manifest(path)
    assert validator_records[0]["clip_id"] == "demo"
    assert validator_records[0]["frames"] == 2


# ==========================================================================
# shipped-artifact checks
# ==========================================================================

def test_frozen_manifest_is_complete():
    records = load_source_manifest()
    assert len(records) == EXPECTED_TOTAL
    counts: dict[str, int] = {}
    for record in records:
        counts[record.dataset] = counts.get(record.dataset, 0) + 1
    assert counts == EXPECTED_PER_DATASET
    assert sum(r.frame_count for r in records) == EXPECTED_TOTAL_FRAMES


def test_datasets_dir_ships_no_payloads():
    hits = []
    for pattern in ("*.mp4", "*.npz", "*.npy", "*.jpg", "*.jpeg",
                    "*.tar", "*.zip", "*.part"):
        hits += [str(p) for p in DATASETS_DIR.rglob(pattern)]
    assert not hits, f"data payload shipped under datasets/: {hits}"


def test_manifest_carries_no_privileged_columns():
    text = (DATASETS_DIR / "manifests" / "source_manifest.tsv").read_text(
        encoding="utf-8")
    header = text.splitlines()[0].split("\t")
    for forbidden in ("gt_tier", "gt_path", "gt_sha256", "method_lane",
                      "gt_object"):
        assert forbidden not in header
    assert "source_frame_ids" in header and "slice_id" in header


def test_docs_carry_official_links_and_language_toggles():
    readme = (ROOT / "docs" / "datasets.md").read_text(encoding="utf-8")
    readme_cn = (ROOT / "docs" / "datasets_cn.md").read_text(encoding="utf-8")
    for dataset, link in {
        "HOT3D": "huggingface.co/datasets/bop-benchmark/hot3d",
        "HOI4D": "hoi4d.github.io",
        "H2O": "h2odataset.ethz.ch",
        "FPHA": "github.com/guiggh/hand_pose_action",
    }.items():
        for name, text in (("datasets.md", readme), ("datasets_cn.md", readme_cn)):
            assert link in text, f"{dataset} official link missing from {name}"
    assert "](datasets_cn.md)" in readme, "datasets.md: toggle to CN missing"
    assert "](datasets.md)" in readme_cn, "datasets_cn.md: toggle to EN missing"


def test_single_authoritative_manifest():
    """Exactly one public manifest: the TSV. No duplicate JSON roster."""
    manifests = sorted(p.name for p in (DATASETS_DIR / "manifests").iterdir())
    assert manifests == ["source_manifest.tsv"], manifests




# ==========================================================================
# regression tests for the release-round P0 fixes
# ==========================================================================

@needs_ffmpeg
def test_batch_builds_keep_each_others_manifest_records(workspace):
    """Building dataset B into the same output must not drop dataset A."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    for dataset in ("hot3d", "h2o"):
        assert prepare_mod.main([
            "--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", dataset, "--sources-json", str(sources_map),
            "--output", str(output)]) in (0, 1)
    rows = [json.loads(line) for line
            in (output / "native_manifest.jsonl").read_text().splitlines()]
    datasets = {row["dataset"] for row in rows}
    assert {"HOT3D", "H2O"} <= datasets, rows
    ids = [row["clip_id"] for row in rows]
    assert len(ids) == len(set(ids))  # no duplicates after re-running a dataset
    # deleting an output drops its stale record on the next run
    shutil.rmtree(output / "clips" / "001997")
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--dataset", "h2o", "--sources-json", str(sources_map),
                      "--output", str(output)])
    rows = [json.loads(line) for line
            in (output / "native_manifest.jsonl").read_text().splitlines()]
    assert "001997" not in {row["clip_id"] for row in rows}


@needs_ffmpeg
def test_completion_marker_not_trusted_blindly(workspace):
    """A marker whose output is gone (or format changed) forces a rebuild."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    args = ["--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", "hot3d", "--sources-json", str(sources_map),
            "--output", str(output)]
    prepare_mod.main(args)
    video = output / "clips" / "001997" / "video.mp4"
    video.unlink()  # output destroyed, marker remains
    prepare_mod.main(args)
    assert video.is_file(), "deleted output must be rebuilt, not skipped"
    # switching format also rebuilds (marker format mismatch)
    prepare_mod.main(args + ["--format", "frames"])
    assert (output / "clips" / "001997" / "frames").is_dir()


@needs_ffmpeg
def test_verifier_rejects_fake_frame_files(workspace):
    """Text files named .jpg must not pass verification."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    args = ["--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", "hot3d", "--sources-json", str(sources_map),
            "--output", str(output), "--format", "frames"]
    prepare_mod.main(args)
    frames_dir = output / "clips" / "001997" / "frames"
    for frame in sorted(frames_dir.glob("*.jpg")):
        frame.write_text("this is not an image\n" * 8)
    code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"])
    report = json.loads((output / "verification_report.json").read_text())
    entry = report["slices"][0]
    assert code == 1
    assert entry["status"] in ("INVALID_FRAMES", "RESOLUTION_MISMATCH",
                               "INVALID_VIDEO")
    assert report["outcome"] == "invalid_dataset"


@needs_ffmpeg
def test_verifier_checks_frame_numbering(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    args = ["--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", "hot3d", "--sources-json", str(sources_map),
            "--output", str(output), "--format", "frames"]
    prepare_mod.main(args)
    frames_dir = output / "clips" / "001997" / "frames"
    (frames_dir / "000003.jpg").rename(frames_dir / "000009.jpg")  # gap + jump
    verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                     "--relaxed-manifest"])
    report = json.loads((output / "verification_report.json").read_text())
    detail = report["slices"][0]["detail"]
    assert report["slices"][0]["status"] == "INVALID_FRAMES"
    assert 3 in detail.get("missing", [])
    # identical-content frames are NOT an error by themselves
    prepare_mod.main(args + ["--force"])
    first = (frames_dir / "000000.jpg").read_bytes()
    for name in ("000001.jpg", "000002.jpg", "000003.jpg"):
        (frames_dir / name).write_bytes(first)
    code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest", "--dataset", "hot3d"])
    assert code == 0  # same pixels, valid naming: legal (subset outcome)


@needs_ffmpeg
def test_verifier_cross_checks_native_manifest(workspace):
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    args = ["--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", "hot3d", "--sources-json", str(sources_map),
            "--output", str(output)]
    prepare_mod.main(args)
    path = output / "native_manifest.jsonl"
    lines = path.read_text().splitlines()
    ghost = json.loads(lines[0])
    ghost["clip_id"], ghost["frames"] = "ghost-clip", 999
    path.write_text("\n".join(lines + [lines[0], json.dumps(ghost)]) + "\n")
    code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"])
    report = json.loads((output / "verification_report.json").read_text())
    kinds = {issue["kind"] for issue in report["native_manifest"]["issues"]}
    assert code == 1
    assert {"DUPLICATE_CLIP_ID", "UNKNOWN_CLIP_ID"} <= kinds


# ==========================================================================
# regression tests for the final-round fixes
# ==========================================================================

def test_corrupt_cache_is_quarantined_and_redownloaded(server, tmp_path):
    """A cached file of the wrong size is never used or labeled 'unverified'."""
    from egohoir_eval.datasets.download import UrlItem, execute_plan, cache_state
    url, payload, _ = server
    import hashlib
    dest = tmp_path / "cache" / "train_aria" / "clip-000001.tar"
    item = UrlItem(key="clip-000001.tar", url=url, dest=dest,
                   sha256=hashlib.sha256(payload.read_bytes()).hexdigest(),
                   size=payload.stat().st_size)
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"corrupted bytes")          # known size mismatch too
    assert cache_state(item) == "corrupt"
    execute_plan([item])
    assert item.status == "downloaded"            # re-fetched, not skipped
    # the corrupt copy was moved aside from the live name; the live file is the fetched one
    quarantine = dest.with_name(dest.name + ".corrupt")
    assert quarantine.read_bytes() == b"corrupted bytes"
    assert dest.read_bytes() == payload.read_bytes()


def test_corrupt_cache_failure_is_reported(tmp_path, monkeypatch):
    """Redownload failure => failed status, never 'usable'."""
    from egohoir_eval.datasets.download import UrlItem, execute_plan, cache_state
    monkeypatch.setattr("egohoir_eval.datasets.download.RETRY_BACKOFF_SECONDS", 0.05)
    dest = tmp_path / "cache" / "train_aria" / "clip-x.tar"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"bad")
    item = UrlItem(key="clip-x.tar", url="http://127.0.0.1:9/unreachable.tar",
                   dest=dest, sha256="0" * 64, size=4)   # the hub publishes 4 bytes; 3 are on disk
    assert cache_state(item) == "corrupt"
    execute_plan([item], log=lambda *a: None)
    assert item.status == "failed" and item.error


@needs_ffmpeg
def test_shuffled_tar_members_ordered_by_frame_id(tmp_path):
    """Output ordinals follow frame ids, never tar listing order."""
    import subprocess
    import tarfile
    from egohoir_eval.datasets.adapters import get_adapter
    from egohoir_eval.datasets.manifest import SliceRecord
    tar_path = tmp_path / "clip-009991.tar"
    with tarfile.open(tar_path, "w") as archive:
        for frame_id, color in [(1, "green"), (0, "red")]:  # shuffled
            jpeg = tmp_path / f"f{frame_id}.jpg"
            subprocess.run(
                ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                 f"color=c={color}:s=32x24", "-frames:v", "1", str(jpeg)],
                check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            archive.add(jpeg, arcname=f"{frame_id:06d}.image_214-1.jpg")
    record = SliceRecord(slice_id="009991", dataset="HOT3D", frame_count=2,
                         fps=30, resolution="32x24", source_release="HOT3D-Aria",
                         source_sequence="P_t", camera_stream="214-1",
                         source_frame_ids="0-based:0..1", object_prompt="o")
    adapter = get_adapter("HOT3D")
    handle = adapter.locate_source(record, tmp_path)
    build = adapter.extract_clip(record, handle, tmp_path / "out", "frames")
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(build.frames_path / "000000.jpg"),
         "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, check=True).stdout
    import numpy as np
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
    assert pixels[:, 0].mean() > 200 and pixels[:, 1].mean() < 60  # frame 0 = red


@needs_ffmpeg
def test_duplicate_frame_id_in_tar_rejected(tmp_path):
    import tarfile
    from egohoir_eval.datasets.adapters.base import ExtractionError
    from egohoir_eval.datasets.adapters import get_adapter
    from egohoir_eval.datasets.manifest import SliceRecord
    from tests.fixtures import make_jpeg
    tar_path = tmp_path / "clip-009992.tar"
    with tarfile.open(tar_path, "w") as archive:
        for _ in range(2):  # same frame id twice
            jpeg = tmp_path / "dup.jpg"
            make_jpeg(jpeg, "red")
            archive.add(jpeg, arcname="000000.image_214-1.jpg")
        archive.add(tmp_path / "dup.jpg", arcname="000001.image_214-1.jpg")
    record = SliceRecord(slice_id="009992", dataset="HOT3D", frame_count=2,
                         fps=30, resolution="32x24", source_release="HOT3D-Aria",
                         source_sequence="P_t", camera_stream="214-1",
                         source_frame_ids="0-based:0..1", object_prompt="o")
    adapter = get_adapter("HOT3D")
    handle = adapter.locate_source(record, tmp_path)
    with pytest.raises(ExtractionError, match="duplicate frame id"):
        adapter.extract_clip(record, handle, tmp_path / "out", "frames")


@needs_ffmpeg
def test_native_manifest_path_strictness(workspace):
    """Missing path field / foreign clip / escaping path are all rejected."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--dataset", "hot3d", "--sources-json", str(sources_map),
                      "--output", str(output)])
    # also build h2o so a second clip exists to point at
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--dataset", "h2o", "--sources-json", str(sources_map),
                      "--output", str(output)])
    path = output / "native_manifest.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    by_id = {row["clip_id"]: row for row in rows}

    def run_verify():
        code = verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                                "--relaxed-manifest"])
        report = json.loads((output / "verification_report.json").read_text())
        return code, {issue["kind"] for issue in
                      report["native_manifest"]["issues"]}

    # a) missing path field
    row = by_id["001997"]
    saved = row.pop("video_path")
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    code, kinds = run_verify()
    assert "MISSING_PATH_FIELD" in kinds and code == 1
    row["video_path"] = saved

    # b) path pointing at another clip
    row["video_path"] = "clips/001998/video.mp4"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    code, kinds = run_verify()
    assert "PATH_NOT_CANONICAL" in kinds and code == 1
    row["video_path"] = saved

    # c) escaping path
    row["video_path"] = "../../etc/passwd"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    code, kinds = run_verify()
    assert "PATH_NOT_CANONICAL" in kinds and code == 1
    row["video_path"] = saved

    # restored manifest verifies again
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    code, kinds = run_verify()
    assert not kinds and code in (0, 1)  # full-population incompleteness ok


@needs_ffmpeg
def test_stale_marker_with_changed_frame_selection(workspace):
    """A marker from a different frame selection must trigger a rebuild."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    args = ["--manifest", str(manifest), "--relaxed-manifest",
            "--dataset", "hot3d", "--sources-json", str(sources_map),
            "--output", str(output)]
    prepare_mod.main(args)
    marker_path = output / "clips" / "001997" / ".complete"
    marker = json.loads(marker_path.read_text())
    marker["provenance"]["frame_ids"] = "0-based:0..99"  # forged selection
    marker_path.write_text(json.dumps(marker))
    prepare_mod.main(args)  # no --force: the stale marker must not be trusted
    marker = json.loads(marker_path.read_text())
    assert marker["provenance"]["frame_ids"] == "0-based:0..5"


@needs_ffmpeg
def test_prepare_never_builds_from_another_subjects_take(tmp_path):
    """An absent take is MISSING_SOURCE — never another subject's
    same-numbered take silently built as VALID."""
    source_root = tmp_path / "src"
    make_fpha_dir(source_root, "Subject_1", "pour_milk", "9", frames=10)

    def row(slice_id, sequence):
        return dict(slice_id=slice_id, dataset="FPHA", frame_count=6, fps=30,
                    resolution=RES, source_release="FPHA-annotations-v1_1",
                    source_sequence=sequence, camera_stream="color",
                    source_frame_ids="0-based:2..7", object_prompt="milk")

    manifest = synthetic_manifest(tmp_path, [
        row("fpha-s_1-pour-milk-9", "Subject_1/pour_milk/9"),
        row("fpha-s_2-pour-milk-9", "Subject_2/pour_milk/9")])
    output = tmp_path / "egohoir-data"
    code = prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                             "--dataset", "fpha", "--source-root", str(source_root),
                             "--output", str(output)])
    assert code == 1
    report = json.loads((output / "preparation_report.json").read_text())
    status = {entry["slice_id"]: entry["status"] for entry in report["slices"]}
    assert status == {"fpha-s_1-pour-milk-9": "VALID",
                      "fpha-s_2-pour-milk-9": "MISSING_SOURCE"}
    assert not (output / "clips" / "fpha-s_2-pour-milk-9").exists()
    native = [json.loads(line) for line in
              (output / "native_manifest.jsonl").read_text().splitlines()]
    assert [record["clip_id"] for record in native] == ["fpha-s_1-pour-milk-9"]


# ------------------------------------------- dataset version / manifest identity

def test_frozen_manifest_identity_is_pinned():
    """The shipped roster has one version. Its digest and the version label
    are pinned together, so the TSV cannot change without a deliberate bump."""
    from egohoir_eval.datasets.manifest import (DATASET_VERSION, FROZEN_MANIFEST_SHA256, MANIFEST_SCHEMA,
                                   manifest_digest, manifest_identity)
    assert isinstance(DATASET_VERSION, str) and DATASET_VERSION
    assert manifest_identity() == {"sha256": FROZEN_MANIFEST_SHA256, "format": "tsv",
                                   "schema": MANIFEST_SCHEMA, "dataset_version": DATASET_VERSION}
    assert manifest_digest() == FROZEN_MANIFEST_SHA256


def test_manifest_identity_distinguishes_versions(tmp_path):
    from egohoir_eval.datasets.manifest import FROZEN_MANIFEST_SHA256, manifest_identity
    lines = DEFAULT_MANIFEST_PATH.read_text(encoding="utf-8").splitlines()
    column = lines[0].split("\t").index("frame_count")
    cells = lines[1].split("\t")
    cells[column] = str(int(cells[column]) + 1)          # one frame more in the first clip
    lines[1] = "\t".join(cells)
    other_version = tmp_path / "other_version.tsv"
    other_version.write_text("\n".join(lines) + "\n", encoding="utf-8")
    identity = manifest_identity(other_version)
    assert identity["sha256"] != FROZEN_MANIFEST_SHA256
    assert identity["schema"] is None and identity["dataset_version"] is None
    assert manifest_identity(other_version) == identity    # deterministic


@needs_ffmpeg
def test_prepare_and_verify_reports_name_the_manifest_version(workspace, capsys):
    from egohoir_eval.datasets.manifest import manifest_digest
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--sources-json", str(sources_map), "--output", str(output)])
    preparation = json.loads((output / "preparation_report.json").read_text())
    assert preparation["manifest_identity"]["sha256"] == manifest_digest(manifest)
    assert preparation["manifest_identity"]["dataset_version"] is None   # synthetic, not the frozen roster
    assert "manifest sha256 " in capsys.readouterr().out
    assert verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"]) == 0
    report = json.loads((output / "verification_report.json").read_text())
    assert report["manifest_digest"] == preparation["manifest_identity"]["sha256"]
    assert report["manifest_schema"] is None and report["dataset_version"] is None
    assert "manifest sha256 " in capsys.readouterr().out


# --------------------------------------------- system tools (ffmpeg / ffprobe)

@needs_ffmpeg
def test_verify_without_ffprobe_is_one_clear_line_not_a_traceback(workspace, monkeypatch, capsys):
    """A prepared dataset cannot be probed without ffprobe: the verifier says
    so in one line and exits 1 — every clip a traceback, never."""
    tmp_path, manifest, sources_map = workspace
    output = tmp_path / "egohoir-data"
    prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest",
                      "--sources-json", str(sources_map), "--output", str(output)])
    monkeypatch.setattr(verify_mod.shutil, "which", lambda name: None)
    assert verify_mod.main(["--root", str(output), "--manifest", str(manifest),
                            "--relaxed-manifest"]) == 1
    out = capsys.readouterr().out
    assert "ffprobe not found on PATH" in out and "Traceback" not in out


def test_missing_ffprobe_binary_is_a_typed_condition(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory", "ffprobe")
    monkeypatch.setattr(verify_mod.subprocess, "run", missing)
    with pytest.raises(ValueError, match="ffprobe not found on PATH"):
        verify_mod._probe_image(Path("frame.png"))


@needs_ffmpeg
def test_image_sequence_frames_mode_needs_no_ffmpeg(tmp_path, monkeypatch):
    """FPHA --format frames is a byte copy of the official frames: the only
    build step that works without ffmpeg. The video mode reports a typed
    EXTRACTION_FAILED instead of crashing."""
    make_fpha_dir(tmp_path / "sources" / "fpha", "Subject_1", "pour_milk", "1", frames=4)
    manifest = synthetic_manifest(tmp_path, [
        dict(slice_id="fpha-s-1-pour-milk-1", dataset="FPHA", frame_count=4, fps=30,
             resolution=RES, source_release="FPHA-annotations-v1_1",
             source_sequence="Subject_1/pour_milk/1", camera_stream="color",
             source_frame_ids="0-based:0..3", object_prompt="milk")])
    monkeypatch.setattr("egohoir_eval.datasets.adapters.base.ffmpeg_available", lambda: False)
    monkeypatch.setattr(verify_mod.shutil, "which", lambda name: None)
    assert prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest", "--dataset", "fpha",
                             "--source-root", str(tmp_path / "sources" / "fpha"),
                             "--output", str(tmp_path / "frames"), "--format", "frames"]) == 0
    built = tmp_path / "frames" / "clips" / "fpha-s-1-pour-milk-1" / "frames"
    assert sorted(p.name for p in built.iterdir()) == [f"{i:06d}.jpeg" for i in range(4)]
    source = tmp_path / "sources" / "fpha" / "Video_files" / "Subject_1" / "pour_milk" / "1" / "color"
    assert (built / "000000.jpeg").read_bytes() == (source / "color_000000.jpeg").read_bytes()
    assert prepare_mod.main(["--manifest", str(manifest), "--relaxed-manifest", "--dataset", "fpha",
                             "--source-root", str(tmp_path / "sources" / "fpha"),
                             "--output", str(tmp_path / "video")]) == 1
    report = json.loads((tmp_path / "video" / "preparation_report.json").read_text())
    assert report["status_counts"] == {"EXTRACTION_FAILED": 1}
