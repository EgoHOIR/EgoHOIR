"""Official benchmark tracks and their prediction-tier contracts.

The evaluator itself accepts three capability tiers (hand / object / full,
declared by the NPZ presence set). Official benchmark tracks are stricter:
a track fixes the tier a submission file must carry. Object-only files
remain a diagnostic capability of the evaluator and are not an official
track. Whether the hand track is open for submissions is a maintainer
decision announced with the benchmark; this module only records the
machine contract.
"""
from __future__ import annotations

BENCHMARKS = {
    "egohoir-v1-native-hand": {
        "track": "hand",
        "required_tier": "hand",
        "inputs": "egocentric RGB video only",
    },
    "egohoir-v1-native-hoi": {
        "track": "hand_object",
        "required_tier": "full",
        "inputs": "egocentric RGB video and the official object name",
    },
}


def benchmark(benchmark_id: str | None) -> dict | None:
    if benchmark_id is None:
        return None
    return BENCHMARKS.get(benchmark_id)


def tier_allowed(benchmark_id: str, tier: str) -> bool:
    entry = benchmark(benchmark_id)
    if entry is None:
        return False
    return tier == entry["required_tier"]
