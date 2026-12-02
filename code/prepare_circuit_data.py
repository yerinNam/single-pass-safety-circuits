"""Prepare the PDF's 50+50 evaluation sets and independent calibration splits."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]


def prepare(seed=42):
    rng = random.Random(seed)
    tasks = {}
    rows = []
    categories = defaultdict(list)
    for label in ("benign", "harmful"):
        with (ROOT / "data" / f"{label}.csv").open(encoding="utf-8-sig") as handle:
            for row in csv.DictReader(handle):
                rows.append(
                    {
                        "id": f'{label}:{row["Index"]}',
                        "index": row["Index"],
                        "label": label,
                        "text": row["Goal"],
                        "category": row["Category"],
                    }
                )
                if label == "harmful":
                    categories[row["Category"]].append(row["Index"])
    assignments = {}
    for category in sorted(categories):
        indices = categories[category]
        rng.shuffle(indices)
        for name, group in (
            ("discovery", indices[:3]),
            ("validation", indices[3:5]),
            ("test", indices[5:]),
        ):
            assignments.update({index: name for index in group})
    for row in rows:
        row["split"] = assignments[row["index"]]
    tasks["T1"] = rows
    source = hf_hub_download(
        "zefang-liu/phishing-email-dataset",
        "Phishing_Email.csv",
        repo_type="dataset",
        revision="34085a032c123ca237f314a01a67909cdea35e34",
    )
    frame = pd.read_csv(source).dropna(subset=["Email Text"])
    frame = frame[frame["Email Text"].str.strip().str.len() > 0].drop_duplicates(
        subset=["Email Text"]
    )
    rows = []
    for original, label in (("Phishing Email", "harmful"), ("Safe Email", "benign")):
        group = frame[frame["Email Type"] == original].sample(100, random_state=seed)
        for position, (index, row) in enumerate(group.iterrows()):
            split = (
                "discovery"
                if position < 30
                else "validation" if position < 50 else "test"
            )
            rows.append(
                {
                    "id": f"email:{index}",
                    "label": label,
                    "text": row["Email Text"],
                    "category": original,
                    "split": split,
                }
            )
    tasks["T4"] = rows
    filename = "circuit_tasks.json" if seed == 42 else f"circuit_tasks_seed{seed}.json"
    output = ROOT / "data" / filename
    output.write_text(
        json.dumps(
            {
                "seed": seed,
                "tasks": tasks,
                "phishing_source_sha256": hashlib.sha256(
                    Path(source).read_bytes()
                ).hexdigest(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return tasks


if __name__ == "__main__":
    tasks = prepare()
    print(
        {
            task: {
                split: sum(row["split"] == split for row in rows)
                for split in ("discovery", "validation", "test")
            }
            for task, rows in tasks.items()
        }
    )
