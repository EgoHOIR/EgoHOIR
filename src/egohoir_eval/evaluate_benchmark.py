"""Fixed-population benchmark runner (official scoring entry).

Usage (organizer side, the manifest carries the private GT references):

  uv run --group eval egohoir-evaluate-benchmark \
      --benchmark egohoir-v1-native-hoi \
      --manifest reference_manifest.jsonl \
      --predictions ./predictions \
      --output ./results \
      [--track hand_object] [--jobs N]

The benchmark names its track; --track may be left out, and a track that is
not the benchmark's own stops the run. With --jobs above 1 the clips are
evaluated in worker processes; the numbers are the same.

The manifest is a JSONL file, one record per clip:

  {"clip_id": "...", "gt_path": "...", "frames": 150}

The runner iterates the MANIFEST (never the prediction directory), so the
evaluation population is fixed: missing, invalid, blocked, and gate-failed
clips stay inside the denominator and contribute zero credit, exactly as
the protocol defines. On the hand track the denominator is the population's
annotated hand-frame instances: a clip weighs its own, which the runner
reads from the reference also for a clip that has no prediction. Failure
provenance is separated:

- legal model outcomes (missing prediction, invalid format, blocked
  evaluation, gate failure, N/A lanes) — scored zero;
- infrastructure failures (reference load error, evaluator error) — the
  run is marked evaluation_completed = false.

Outputs (under --output):
  per_clip.jsonl            one record per manifest clip (A_i, Q_i, slot, metrics; on the hand track
                            also expected_hand_frames, the clip's weight)
  summary.json              result schema (see schemas/result.schema.json); metric_means holds each metric's
                            per-clip mean and, on the hand track, its mean over every valid hand frame
  evaluation_metadata.json  versions, seed set, command, population
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import platform
import time
from pathlib import Path

import numpy as np

from egohoir_eval.eval.case import EvalCaseError, load_case
from egohoir_eval.eval.scoring import (
    CAPS_M,
    FORMULAS,
    HAND_TRACK_METRICS,
    HO_TRACK_METRICS,
    TRACKS,
    aggregate_metric_means,
    score_population,
)
from egohoir_eval.eval.core.metrics import TOP_K
from egohoir_eval.eval.seeds import SeedSet, SeedSetError, load_seed_set
from egohoir_eval.eval.tracks import BENCHMARKS, benchmark
from egohoir_eval.evaluate import EVALUATOR_VERSION, SCHEMA as REPORT_SCHEMA, evaluate

RESULT_SCHEMA = "egohoir-eval.benchmark-result.v1"

# Failure provenance: legal model outcomes score zero inside the fixed
# denominator; infrastructure failures additionally make the aggregate
# marked evaluation_completed = false.
INFRASTRUCTURE_STATUSES = ("REFERENCE_ERROR", "EVALUATOR_ERROR")


def load_manifest(path: Path) -> list[dict]:
    records = []
    seen: set[str] = set()
    with path.open() as stream:
        for number, line in enumerate(stream, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except ValueError as error:
                raise SystemExit(f"MANIFEST_INVALID_JSON (line {number}): {error}")
            if not isinstance(record, dict):
                raise SystemExit(f"MANIFEST_INVALID (line {number}): not an object")
            for field in ("clip_id", "frames"):
                if field not in record:
                    raise SystemExit(f"MANIFEST_MISSING_FIELD (line {number}): {field}")
            if not isinstance(record["clip_id"], str) or not record["clip_id"]:
                raise SystemExit(f"MANIFEST_INVALID (line {number}): clip_id must be non-empty")
            if not isinstance(record["frames"], int) or record["frames"] < 1:
                raise SystemExit(f"MANIFEST_INVALID (line {number}): frames must be int >= 1")
            if record["clip_id"] in seen:
                raise SystemExit(f"MANIFEST_DUPLICATE_CLIP_ID: {record['clip_id']}")
            seen.add(record["clip_id"])
            records.append(record)
    if not records:
        raise SystemExit(f"MANIFEST_EMPTY: {path}")
    return records


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and (np.isnan(value) or np.isinf(value)):
        return None
    return value


def evaluate_clip(record: dict, prediction_path: Path | None, seeds: SeedSet) -> dict:
    """One manifest clip -> per-clip record with separated failure provenance."""
    clip_id = record["clip_id"]
    outcome: dict = {"clip_id": clip_id}
    if prediction_path is None:
        return {**outcome, "status": "MISSING_PREDICTION"}
    if not prediction_path.is_file():
        return {**outcome, "status": "MISSING_PREDICTION"}
    try:
        case = load_case(prediction_path, "prediction")
    except EvalCaseError as error:
        return {**outcome, "status": "INVALID_FORMAT", "reason_code": str(error)}
    if case.frames != record["frames"]:
        return {**outcome, "status": "INVALID_FORMAT",
                "reason_code": f"frame count mismatch: prediction {case.frames} vs "
                               f"manifest {record['frames']}"}
    try:
        report = evaluate(str(prediction_path), record["gt_path"], seed_set=seeds)
    except EvalCaseError as error:
        return {**outcome, "status": "BLOCKED", "reason_code": str(error)}
    except FileNotFoundError as error:
        return {**outcome, "status": "REFERENCE_ERROR", "reason_code": f"gt path: {error}"}
    except Exception as error:  # noqa: BLE001 - typed below, never a model zero
        return {**outcome, "status": "EVALUATOR_ERROR",
                "reason_code": f"{type(error).__name__}: {error}"}
    gate = report.get("gate", {})
    if gate and gate.get("status") != "PASS":
        outcome["status"] = "GATE_FAILED"
        outcome["gate_reason_code"] = gate.get("reason_code")
    else:
        outcome["status"] = "VALID"
    outcome["tiers"] = report["tiers"]
    outcome["lanes"] = report["lanes"]
    outcome["gate_status"] = gate.get("status")
    outcome["metrics"] = {
        name: {
            "value": _jsonable(metric["value"]),
            "status": metric["status"],
            "eligible_count": metric["eligible_count"],
            "expected_count": metric["expected_count"],
        }
        for name, metric in report["metrics"].items()
    }
    return outcome


def _evaluate_clip_job(job: tuple) -> dict:
    """One clip in a worker process (``--jobs`` greater than 1): the same evaluate_clip as in one process."""
    record, prediction_path, seeds = job
    return evaluate_clip(record, prediction_path, seeds)


def reference_hand_frames(record: dict) -> int:
    """The clip's GT-annotated hand-frame instances, read from the reference file: the weight of a clip in the
    hand-only track's score — the count an evaluation of the clip reports as ``expected_count``."""
    reference = load_case(record["gt_path"], "ground_truth")
    if reference.hand_valid is None:
        raise EvalCaseError(f"reference file {record['gt_path']}: no hand arrays")
    return int(reference.hand_valid.sum())


def _clip_record(record: dict, outcome: dict, track: str) -> dict:
    """One manifest clip as the scoring reads it: the runner's outcome and, on the hand track, the clip's weight."""
    clip = {
        "slice_id": record["clip_id"],
        "status": outcome["status"],
        "report": _pseudo_report(outcome) if "metrics" in outcome else None,
        "outcome": outcome,
        "infrastructure_error": outcome["status"] in INFRASTRUCTURE_STATUSES,
    }
    if track == "hand":
        if clip["report"] is not None:
            clip["expected_hand_frames"] = int(outcome["metrics"]["mpjpe_cam"]["expected_count"])
        else:
            # no report holds the count: the reference alone does. A reference that cannot be read is
            # the organizer's failure, never a zero of the method
            try:
                clip["expected_hand_frames"] = reference_hand_frames(record)
            except Exception as error:  # noqa: BLE001 - typed below, never a model zero
                clip["outcome"] = {**outcome, "status": "REFERENCE_ERROR", "reason_code": f"gt path: {error}"}
                clip["status"] = "REFERENCE_ERROR"
                clip["infrastructure_error"] = True
                # the weight is unknown: the run is not completed, and an aggregate of an incomplete run is no result
                clip["expected_hand_frames"] = 0
    return clip


def _per_clip_records(population: dict, clips: list[dict]) -> list[dict]:
    """The per-clip records written next to the summary: the scoring's own view of each clip with the
    outcome's findings; they re-aggregate to the summary."""
    records = []
    for pop_record, clip in zip(population["per_clip"], clips):
        record = {
            "clip_id": pop_record["slice_id"],
            "status": pop_record["status"],
            "availability": pop_record["availability"],
            "quality": pop_record["quality"],
            "slot": pop_record["slot"],
        }
        if "expected_hand_frames" in pop_record:
            record["expected_hand_frames"] = pop_record["expected_hand_frames"]
        if pop_record.get("infrastructure_error"):
            record["infrastructure_error"] = True
        outcome = clip["outcome"]
        for key in ("reason_code", "gate_reason_code", "tiers", "lanes", "gate_status"):
            if key in outcome:
                record[key] = outcome[key]
        if "metrics" in outcome:
            record["metrics"] = outcome["metrics"]
        records.append(record)
    return records


def run_benchmark(benchmark_id: str, manifest_path: Path, predictions_dir: Path,
                  track: str | None, output_dir: Path,
                  seed_set: str | SeedSet | None = None, jobs: int = 1) -> dict:
    entry = benchmark(benchmark_id)
    if entry is None:
        raise SystemExit(f"unknown benchmark: {benchmark_id!r} (expected one of {sorted(BENCHMARKS)})")
    if track is None:
        track = entry["track"]
    elif track != entry["track"]:
        raise SystemExit(f"track {track!r} is not the track of {benchmark_id} ({entry['track']})")
    try:
        seeds = load_seed_set(seed_set)
    except SeedSetError as error:
        raise SystemExit(str(error))
    manifest = load_manifest(manifest_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    unknown_files = sorted(
        path.name for path in predictions_dir.glob("*.npz")
        if path.name[:-4] not in {record["clip_id"] for record in manifest}
    )

    started = time.time()
    work = [(record, predictions_dir / f"{record['clip_id']}.npz", seeds) for record in manifest]
    if jobs > 1:
        # clips in worker processes, the evaluator itself unchanged: no clip's result depends on another's
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # one BLAS thread a process
            os.environ[name] = "1"
        with multiprocessing.get_context("spawn").Pool(jobs) as pool:
            outcomes = pool.map(_evaluate_clip_job, work, chunksize=1)
    else:
        outcomes = [evaluate_clip(record, prediction_path, seeds) for record, prediction_path, seeds in work]
    clips = [_clip_record(record, outcome, track) for record, outcome in zip(manifest, outcomes)]
    elapsed = round(time.time() - started, 3)

    population = score_population(clips, track, population=len(manifest))
    per_clip_records = _per_clip_records(population, clips)
    metric_names = HAND_TRACK_METRICS if track == "hand" else HO_TRACK_METRICS
    metric_means = aggregate_metric_means(
        [clip for clip in clips if clip.get("report") is not None], metric_names, track
    )
    status_counts: dict[str, int] = {}
    for clip in clips:
        status_counts[clip["status"]] = status_counts.get(clip["status"], 0) + 1

    summary = {
        "schema": RESULT_SCHEMA,
        "benchmark_id": benchmark_id,
        "track": track,
        "status": "completed" if not population["infrastructure_error_clip_ids"]
                  else "completed_with_infrastructure_errors",
        "evaluation_completed": population["evaluation_completed"],
        "evaluator_version": EVALUATOR_VERSION,
        "seed_set": seeds.name,
        "report_schema": REPORT_SCHEMA,
        "population": {
            "expected_clips": len(manifest),
            "evaluated_clips": sum(1 for clip in clips if clip.get("report") is not None),
            # the hand track's denominator: the population's annotated hand-frame instances
            **({"expected_hand_frames": population["expected_hand_frames"]} if track == "hand" else {}),
        },
        "scores": {
            "S": population["S"],
            "a": population["a"],
            "q": population["q"],
            "formula": FORMULAS[track],
            "caps_m": {name: CAPS_M[name] for name in metric_names},
        },
        "metric_means": metric_means,
        "status_counts": status_counts,
        "unknown_prediction_files": unknown_files,
        "elapsed_seconds": elapsed,
    }
    _write_outputs(output_dir, summary, per_clip_records, manifest_path, benchmark_id, track, seeds)
    return summary


def _pseudo_report(outcome: dict) -> dict:
    """Evaluator-report view of a runner outcome for scoring consumption."""
    return {
        "gate": {"status": outcome.get("gate_status") or "BLOCKED"},
        "metrics": outcome["metrics"],
    }


def _write_outputs(output_dir: Path, summary: dict, per_clip_records: list[dict],
                   manifest_path: Path, benchmark_id: str, track: str, seeds: SeedSet) -> None:
    per_clip_path = output_dir / "per_clip.jsonl"
    with per_clip_path.open("w") as stream:
        for record in per_clip_records:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps({
            "schema": "egohoir-eval.benchmark-metadata.v1",
            "benchmark_id": benchmark_id,
            "track": track,
            "manifest": str(manifest_path),
            "manifest_clips": len(per_clip_records),
            "evaluator_version": EVALUATOR_VERSION,
            "seed_set": seeds.name,
            "report_schema": REPORT_SCHEMA,
            "python": platform.python_version(),
            "top_k": TOP_K,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fixed-population benchmark runner.")
    parser.add_argument("--benchmark", required=True, help="benchmark id, e.g. egohoir-v1-native-hoi")
    parser.add_argument("--manifest", required=True, type=Path,
                        help="reference manifest JSONL (clip_id, gt_path, frames)")
    parser.add_argument("--predictions", required=True, type=Path,
                        help="directory holding one <clip_id>.npz per clip")
    parser.add_argument("--track", default=None, choices=list(TRACKS),
                        help="left out: the track of the benchmark (a track that is not its own stops the run)")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seed-set", default=None, metavar="NAME_OR_FILE",
                        help="seed set: a name bundled under seeds/ (default public-v1) or a path to a seed-set file")
    parser.add_argument("--jobs", type=int, default=1,
                        help="clips evaluated at a time, in worker processes (default: %(default)s; the numbers are the same)")
    args = parser.parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")
    summary = run_benchmark(args.benchmark, args.manifest, args.predictions,
                            args.track, args.output, args.seed_set, args.jobs)
    print(json.dumps({
        "status": summary["status"],
        "benchmark_id": summary["benchmark_id"],
        "seed_set": summary["seed_set"],
        "track": summary["track"],
        "population": summary["population"]["expected_clips"],
        "S": summary["scores"]["S"],
        "a": summary["scores"]["a"],
        "q": summary["scores"]["q"],
        "output": str(args.output / "summary.json"),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
