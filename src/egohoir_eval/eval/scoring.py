"""Official fixed-denominator scoring (paper protocol).

Formulas are the protocol's own (normative text: docs/protocol.md and docs/spec.md,
"Official scoring"):

- Official score per track:   S = sum(w_i * A_i * Q_i) / sum(w_i)
- Availability:               a = sum(w_i * A_i) / sum(w_i)
- Conditional quality:        q = sum(w_i * A_i * Q_i) / sum(w_i * A_i)   (null if that sum is 0)
- S = a * q

The population is fixed (every manifest clip, including missing and failed
ones). A missing or rejected clip contributes zero credit — it never leaves
the denominator.

What a clip weighs (w_i) is the track's own:

- hand_object: every clip weighs 1, so the formulas read
  S = (1/N) * sum(A_i * Q_i), a = (1/N) * sum(A_i), q = sum(A_i * Q_i) / sum(A_i).
- hand: a clip weighs its GT-annotated hand-frame instances E_i (the hand
  metrics' expected_count), so a clip with 300 of them weighs twice a clip
  with 150: S = sum(E_i * A_i * Q_i) / sum(E_i), a = sum(E_i * A_i) / sum(E_i),
  q = sum(E_i * A_i * Q_i) / sum(E_i * A_i). A clip without a usable
  prediction has A_i = 0 and its annotated hand-frame instances stay in the
  denominator: the runner reads them from the reference
  (``expected_hand_frames``), which holds them also when there is no report.
  (Until 2026-12-11 every clip weighed 1 on this track as well.)

Hand-only track (per clip i):
- A_i = eligible_count / expected_count of the hand metrics — the fraction
  of the clip's GT-annotated hand-frame instances recovered with valid
  predictions (the evaluator's expected_count is exactly that denominator).
- Q_i = 0.5 * acc(mpjpe_cam; 300 mm) + 0.5 * acc(mpjpe_rr; 100 mm).

Hand-object track (per clip i):
- A_i is binary: 1 iff the object lane was evaluated and the registration
  gate passed, else 0.
- Q_i = mean of the five normalized accuracies over D_N, D_V, D_L, D_HO_V,
  D_HO_L with caps (450, 200, 50, 400, 350) mm. A metric that is N/A (e.g.
  missing interaction outputs on a gate-passing clip) contributes zero
  accuracy and the term is retained, so all five terms always enter the
  mean. Hand MPJPE is not part of the hand-object score.

acc(e; T) = max(0, 1 - e/T)  — errors at or beyond the cap score zero.
Values are read unrounded from the evaluator's per-clip reports (metres).

Mean errors of a population (``aggregate_metric_means``), per metric:
- hand_object: mean_m = (1/n) * sum(e_i) over the clips whose metric is
  VALID; ``clips`` is n. A clip whose metric is N/A enters no mean and
  never leaves the population.
- hand: the same mean_m, and hand_frame_mean_m = sum(V_i * e_i) / sum(V_i)
  over those clips, V_i being the clip's valid hand-frame instances
  (``eligible_count``): the mean error over every valid prediction, which
  is the figure the leaderboard reports. ``valid_hand_frames`` is sum(V_i).
  (Until 2026-12-11 the summary carried the per-clip mean alone.)
"""
from __future__ import annotations

import math
from typing import Any

# Metric-specific normalization caps, metres (paper Table thresholds;
# see docs/spec.md, "Official scoring").
CAPS_M = {
    "mpjpe_cam": 0.300,
    "mpjpe_rr": 0.100,
    "D_N": 0.450,
    "D_V": 0.200,
    "D_L": 0.050,
    "D_HO_V": 0.400,
    "D_HO_L": 0.350,
}
HAND_TRACK_METRICS = ("mpjpe_cam", "mpjpe_rr")
HO_TRACK_METRICS = ("D_N", "D_V", "D_L", "D_HO_V", "D_HO_L")
TRACKS = ("hand", "hand_object")
# The formulas as a result's summary names them, one per track.
FORMULAS = {
    "hand": ("S=sum(E_i*A_i*Q_i)/sum(E_i); a=sum(E_i*A_i)/sum(E_i); "
             "q=sum(E_i*A_i*Q_i)/sum(E_i*A_i); E_i=annotated hand-frame instances of clip i"),
    "hand_object": "S=(1/N)sum(A_i*Q_i); a=(1/N)sum(A_i); q=sum(A_i*Q_i)/sum(A_i)",
}


def normalized_accuracy(value: float | None, cap: float) -> float:
    """max(0, 1 - e/T); a missing (None) error scores zero, never N/A."""
    if value is None:
        return 0.0
    accuracy = 1.0 - float(value) / float(cap)
    return accuracy if accuracy > 0.0 else 0.0


def clip_availability_quality(report: dict[str, Any], track: str) -> dict[str, Any]:
    """Per-clip A_i, Q_i, and slot score A_i*Q_i from one evaluator report.

    Returns A_i = 0.0 (and Q_i = None) whenever the track's lane was not
    delivered or produced no usable output — a legal scored outcome worth
    zero, not an error.
    """
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track!r} (expected one of {TRACKS})")
    metrics = report.get("metrics", {})
    if track == "hand":
        hand = metrics.get("mpjpe_cam", {})
        expected = int(hand.get("expected_count", 0) or 0)
        eligible = int(hand.get("eligible_count", 0) or 0)
        if expected <= 0 or eligible <= 0:
            availability = 0.0
            quality = None
        else:
            availability = eligible / expected
            quality = 0.5 * normalized_accuracy(metrics["mpjpe_cam"]["value"], CAPS_M["mpjpe_cam"]) \
                    + 0.5 * normalized_accuracy(metrics["mpjpe_rr"]["value"], CAPS_M["mpjpe_rr"])
        return {"availability": availability, "quality": quality,
                "slot": availability * quality if quality is not None else 0.0,
                "track": "hand"}
    gate = report.get("gate", {})
    if gate.get("status") != "PASS":
        return {"availability": 0.0, "quality": None, "slot": 0.0, "track": "hand_object"}
    quality = sum(
        normalized_accuracy(metrics[name]["value"], CAPS_M[name]) for name in HO_TRACK_METRICS
    ) / len(HO_TRACK_METRICS)
    return {"availability": 1.0, "quality": quality, "slot": quality,
            "track": "hand_object"}


def _hand_frames(clip: dict[str, Any]) -> int:
    """E_i, the weight of a hand-track clip: its GT-annotated hand-frame instances.

    ``expected_hand_frames`` is the count the runner read from the reference. A clip record that carries a
    report alone is weighed by the report's own ``expected_count``.
    """
    count = clip.get("expected_hand_frames")
    if count is None:
        metrics = (clip.get("report") or {}).get("metrics") or {}
        count = (metrics.get("mpjpe_cam") or {}).get("expected_count")
    if count is None:
        raise ValueError(
            f"hand-track clip {clip.get('slice_id')!r} has no annotated hand-frame count: give every clip of the "
            "population its expected_hand_frames (the reference's count), a clip without a report included")
    count = int(count)
    if count < 0:
        raise ValueError(f"hand-track clip {clip.get('slice_id')!r}: annotated hand-frame count {count} is negative")
    return count


def score_population(clips: list[dict[str, Any]], track: str,
                     population: int | None = None) -> dict[str, Any]:
    """Aggregate S/a/q over a fixed population of per-clip records.

    Each clip record carries at least: ``slice_id``, ``status``, and either
    ``report`` (an evaluator report) or a precomputed ``aq`` block. Statuses
    that are legal model outcomes (missing prediction, invalid format,
    blocked evaluation, gate failure) contribute A_i = 0 to the fixed
    denominator; ``infrastructure_error`` flags (reference/evaluator
    errors) additionally mark the aggregate evaluation_completed = false
    (a technical status, not an official certification).

    Hand track: every clip of the population is one record of ``clips``,
    weighed by its annotated hand-frame instances (``expected_hand_frames``,
    or the report's ``expected_count``) — a clip cannot stay in a denominator
    of hand-frame instances without its count.
    """
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track!r} (expected one of {TRACKS})")
    n = population if population is not None else len(clips)
    if n < len(clips) or n <= 0:
        raise ValueError(f"population {n} must cover all {len(clips)} clip records")
    if track == "hand" and n != len(clips):
        raise ValueError(f"the hand track weighs every clip of the population by its annotated hand frames: "
                         f"{n} clips expected, {len(clips)} clip records given")
    infrastructure_errors: list[str] = []
    per_clip: list[dict[str, Any]] = []
    for clip in clips:
        aq = clip.get("aq") or (
            clip_availability_quality(clip["report"], track)
            if clip.get("report") is not None else None
        )
        if aq is None:
            aq = {"availability": 0.0, "quality": None, "slot": 0.0, "track": track}
        record = {
            "slice_id": clip["slice_id"],
            "status": clip.get("status", "VALID"),
            "availability": aq["availability"],
            "quality": aq["quality"],
            "slot": aq["slot"],
        }
        if track == "hand":
            record["expected_hand_frames"] = _hand_frames(clip)
        if clip.get("infrastructure_error"):
            infrastructure_errors.append(clip["slice_id"])
            record["infrastructure_error"] = True
        per_clip.append(record)
    if track == "hand":
        # exactly-rounded sums: the score does not depend on the order the clips are listed in
        sum_e = math.fsum(record["expected_hand_frames"] for record in per_clip)
        sum_a = math.fsum(record["expected_hand_frames"] * record["availability"] for record in per_clip)
        sum_aq = math.fsum(record["expected_hand_frames"] * record["slot"] for record in per_clip)
    else:
        sum_e = n
        sum_a = sum(record["availability"] for record in per_clip)
        sum_aq = sum(record["slot"] for record in per_clip)
    quality = (sum_aq / sum_a) if sum_a > 0 else None
    out = {
        "track": track,
        "population": n,
        "scored_clips": len(per_clip),
        "S": (sum_aq / sum_e) if sum_e else 0.0,
        "a": (sum_a / sum_e) if sum_e else 0.0,
        "q": quality,
        "availability_sum": sum_a,
        "slot_sum": sum_aq,
        "infrastructure_error_clip_ids": infrastructure_errors,
        "evaluation_completed": not infrastructure_errors,
        "per_clip": per_clip,
    }
    if track == "hand":
        out["expected_hand_frames"] = int(sum_e)
    return out


def hand_frame_weighted_mean(values: list[float], valid_hand_frames: list[int]) -> float | None:
    """The hand-only track's mean error over every valid hand-frame instance: each per-clip error
    ``values[i]`` weighs its clip's ``valid_hand_frames[i]`` (the metric's ``eligible_count``).
    Exactly-rounded sums, so the order of the clips does not matter. None when nothing entered."""
    frames = math.fsum(valid_hand_frames)
    return math.fsum(value * count for value, count in zip(values, valid_hand_frames)) / frames if frames else None


def aggregate_metric_means(clips: list[dict[str, Any]],
                           metric_names: tuple[str, ...], track: str) -> dict[str, Any]:
    """Per metric, in metres: ``mean_m``, the unweighted mean of the VALID per-clip values, and
    ``clips``, how many entered it. N/A clips are excluded from the mean but never from the
    population.

    Hand-only track adds ``hand_frame_mean_m``, the mean over every valid hand-frame instance
    (``hand_frame_weighted_mean``), and ``valid_hand_frames``, how many entered: the figure the
    leaderboard reports."""

    if track not in TRACKS:
        raise ValueError(f"unknown track: {track!r} (expected one of {TRACKS})")
    out: dict[str, Any] = {}
    for name in metric_names:
        metrics = [
            clip["report"]["metrics"][name]
            for clip in clips
            if clip.get("report") is not None
            and clip["report"].get("metrics", {}).get(name, {}).get("status") == "VALID"
        ]
        values = [metric["value"] for metric in metrics]
        entry: dict[str, Any] = {
            "mean_m": (sum(values) / len(values)) if values else None,
            "clips": len(values),
        }
        if track == "hand":
            frames = [int(metric["eligible_count"]) for metric in metrics]
            entry["hand_frame_mean_m"] = hand_frame_weighted_mean(values, frames)
            entry["valid_hand_frames"] = sum(frames)
        out[name] = entry
    return out
