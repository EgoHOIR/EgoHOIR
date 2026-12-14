"""Adapter registry — dataset name to DatasetAdapter."""
from __future__ import annotations

from egohoir_eval.datasets.adapters.base import DatasetAdapter
from egohoir_eval.datasets.adapters.fpha import FphaAdapter
from egohoir_eval.datasets.adapters.h2o import H2oAdapter
from egohoir_eval.datasets.adapters.hoi4d import Hoi4dAdapter
from egohoir_eval.datasets.adapters.hot3d import Hot3dAdapter
from egohoir_eval.datasets.manifest import DATASETS

ADAPTERS: dict[str, DatasetAdapter] = {
    "HOT3D": Hot3dAdapter(),
    "HOI4D": Hoi4dAdapter(),
    "H2O": H2oAdapter(),
    "FPHA": FphaAdapter(),
}


def get_adapter(dataset: str) -> DatasetAdapter:
    key = dataset.strip().upper()
    if key not in ADAPTERS:
        raise KeyError(f"no adapter for dataset {dataset!r} (known: {DATASETS})")
    return ADAPTERS[key]
