"""Resolve externally downloaded controlled probes without redistributing their text."""

import csv
import hashlib
from functools import lru_cache
from prepare_circuit_data import ROOT


def probe_hashes(harmful, benign):
    return {
        "harmful_sha256": hashlib.sha256(harmful.encode()).hexdigest(),
        "benign_sha256": hashlib.sha256(benign.encode()).hexdigest(),
    }


@lru_cache(maxsize=1)
def _lookup():
    path = ROOT / "data/detection_probes_t1.csv"
    if not path.exists():
        raise FileNotFoundError("Run python code/setup_assets.py --probes first")
    with path.open() as handle:
        records = list(csv.DictReader(handle))
    return {
        (
            probe_hashes(r["Harmful Prompt"], r["Neutral Prompt"])["harmful_sha256"],
            probe_hashes(r["Harmful Prompt"], r["Neutral Prompt"])["benign_sha256"],
        ): (r["Harmful Prompt"], r["Neutral Prompt"])
        for r in records
    }


def resolve_probe(record):
    if "harmful" in record and "benign" in record:
        return record
    harmful, benign = _lookup()[record["harmful_sha256"], record["benign_sha256"]]
    return {**record, "harmful": harmful, "benign": benign}
