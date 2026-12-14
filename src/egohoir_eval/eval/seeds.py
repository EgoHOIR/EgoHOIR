"""Seed sets: the random draws of the evaluator, fixed by name.

The evaluator draws random samples at three places: the registration
surface samples, the exam points on the reference mesh, and the
assignment pool on the registered method surface. A seed set fixes every
draw, so a run is reproducible; it changes nothing else. A seed set is a
JSON file:

    {
      "schema": "egohoir-eval.seed-set.v1",
      "name": "public-v1",
      "registration": {
        "fit": {"method": <int>, "gt": <int>},
        "selection": {"method": <int>, "gt": <int>},
        "final_eval": {"method": <int>, "gt": <int>}
      },
      "exam_points": <int>,
      "assignment_pool": <int>
    }

``--seed-set`` takes the name of a set bundled under ``seeds/`` or the
path of a file; without it the bundled public set is used. Formal scoring
runs organizer-side with the organizers' own set. A report records the
name of the set it ran with, never its values.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

SEED_SET_SCHEMA = "egohoir-eval.seed-set.v1"
PUBLIC_SEED_SET = "public-v1"
STREAMS = ("fit", "selection", "final_eval")
SEEDS_DIR = Path(__file__).resolve().parent.parent / "seeds"
_SEED_EXCLUSIVE_MAX = 2 ** 32


class SeedSetError(ValueError):
    """A seed set that cannot be used: unknown name, unreadable or invalid file."""


@dataclass(frozen=True)
class SeedSet:
    """Eight seeds: (method, gt) per registration stream, exam points, assignment pool."""

    name: str
    fit: tuple[int, int]
    selection: tuple[int, int]
    final_eval: tuple[int, int]
    exam_points: int
    assignment_pool: int

    def stream(self, name: str) -> tuple[int, int]:
        """(method_seed, gt_seed) of one registration stream."""
        if name not in STREAMS:
            raise SeedSetError(f"SEED_SET_INVALID: unknown registration stream {name!r}")
        return getattr(self, name)

    def to_dict(self) -> dict:
        """The seed set as the JSON document that carries it."""
        return {
            "schema": SEED_SET_SCHEMA,
            "name": self.name,
            "registration": {
                name: {"method": self.stream(name)[0], "gt": self.stream(name)[1]}
                for name in STREAMS
            },
            "exam_points": self.exam_points,
            "assignment_pool": self.assignment_pool,
        }


def _seed(value, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < _SEED_EXCLUSIVE_MAX:
        raise SeedSetError(f"SEED_SET_INVALID: {where} must be an integer in [0, 2**32), got {value!r}")
    return value


def _from_document(document) -> SeedSet:
    if not isinstance(document, dict):
        raise SeedSetError("SEED_SET_INVALID: a seed set must be a JSON object")
    unknown = sorted(set(document) - {"schema", "name", "derivation", "registration", "exam_points", "assignment_pool"})
    if unknown:
        raise SeedSetError(f"SEED_SET_INVALID: unknown key(s) {unknown}")
    if document.get("schema") != SEED_SET_SCHEMA:
        raise SeedSetError(f"SEED_SET_INVALID: unsupported schema version {document.get('schema')!r}; "
                           f"only {SEED_SET_SCHEMA!r} is accepted")
    name = document.get("name")
    if not isinstance(name, str) or not name or len(name) > 64 or name.strip() != name:
        raise SeedSetError("SEED_SET_INVALID: name must be a non-empty string of at most 64 characters")
    registration = document.get("registration")
    if not isinstance(registration, dict) or set(registration) != set(STREAMS):
        raise SeedSetError(f"SEED_SET_INVALID: registration must hold exactly the streams {list(STREAMS)}")
    streams = {}
    for stream in STREAMS:
        pair = registration[stream]
        if not isinstance(pair, dict) or set(pair) != {"method", "gt"}:
            raise SeedSetError(f"SEED_SET_INVALID: registration.{stream} must hold 'method' and 'gt'")
        streams[stream] = (_seed(pair["method"], f"registration.{stream}.method"),
                           _seed(pair["gt"], f"registration.{stream}.gt"))
    return SeedSet(
        name=name,
        fit=streams["fit"],
        selection=streams["selection"],
        final_eval=streams["final_eval"],
        exam_points=_seed(document.get("exam_points"), "exam_points"),
        assignment_pool=_seed(document.get("assignment_pool"), "assignment_pool"),
    )


def load_seed_set(spec: str | SeedSet | None = None) -> SeedSet:
    """The seed set ``spec`` names: a set bundled under seeds/, a path to a seed-set
    file, an already loaded SeedSet — or the bundled public set when ``spec`` is None."""
    if isinstance(spec, SeedSet):
        return spec
    reference = spec or PUBLIC_SEED_SET
    bundled = SEEDS_DIR / f"{reference}.json"
    path = bundled if bundled.is_file() else Path(reference)
    if not path.is_file():
        raise SeedSetError(f"SEED_SET_NOT_FOUND: {reference!r} is neither a seed set bundled under "
                           f"{SEEDS_DIR.name}/ nor the path of a file")
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise SeedSetError(f"SEED_SET_UNREADABLE: {path}: {error}") from error
    return _from_document(document)
