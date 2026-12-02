"""Count the frozen selected neurons by depth and Jeff attention type."""

from pathlib import Path
import numpy as np
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import AutoConfig
from circuit_models import MODELS
from extension_utils import ROOT, OUT, read, flat, write_json


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, comparisons = [], []
    for name, (repo, revision) in MODELS.items():
        folder = (
            Path(HF_HUB_CACHE)
            / ("models--" + repo.replace("/", "--"))
            / "snapshots"
            / revision
        )
        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        config = getattr(config, "text_config", config)
        depth, width = config.num_hidden_layers, config.intermediate_size
        types = list(getattr(config, "layer_types", ["causal"] * depth))
        full = [
            i for i, t in enumerate(types) if name == "jeff" and t == "full_attention"
        ]
        selections = {
            task: read(ROOT / "report/core" / f"{name}_{task}/selections.json")[
                "targeted"
            ]
            for task in ["T1", "T4"]
        }
        for fraction in ["0.01", "0.02", "0.03"]:
            distributions = {}
            for task in selections:
                coordinates = flat(selections[task][fraction]["neurons"])
                counts = np.array(
                    [
                        sum(layer == i for layer, index in coordinates)
                        for i in range(depth)
                    ]
                )
                assert len(coordinates) == counts.sum() and all(
                    0 <= l < depth and 0 <= n < width for l, n in coordinates
                )
                p = counts / max(1, counts.sum())
                positive = p[p > 0]
                full_share = float(p[full].sum()) if full else None
                last = {
                    str(k): {
                        "count": int(counts[-k:].sum()),
                        "share": float(p[-k:].sum()),
                        "uniform_share": k / depth,
                        "enrichment": float(p[-k:].sum() / (k / depth)),
                    }
                    for k in [4, 8]
                }
                record = {
                    "model": name,
                    "task": task,
                    "fraction": float(fraction),
                    "n_layers": depth,
                    "neurons_per_layer": width,
                    "n_selected": int(counts.sum()),
                    "counts": counts.tolist(),
                    "shares": p.tolist(),
                    "layer_types": types,
                    "bidirectional_full_layers": full,
                    "last_layers": last,
                    "mean_relative_depth": float(
                        sum(p[i] * (i + 1) / depth for i in range(depth))
                    ),
                    "normalized_layer_entropy": float(
                        -(positive * np.log(positive)).sum() / np.log(depth)
                    ),
                    "effective_layer_count": float(1 / (p * p).sum()),
                    "bidirectional_full_share": full_share,
                    "bidirectional_full_uniform_share": (
                        len(full) / depth if full else None
                    ),
                    "bidirectional_full_enrichment": (
                        full_share / (len(full) / depth) if full else None
                    ),
                }
                records.append(record)
                distributions[task] = p
            a, b = distributions["T1"], distributions["T4"]
            middle = (a + b) / 2
            divergence = sum(
                float(np.sum(p[p > 0] * np.log(p[p > 0] / middle[p > 0]))) / 2
                for p in [a, b]
            )
            left = flat(selections["T1"][fraction]["neurons"])
            right = flat(selections["T4"][fraction]["neurons"])
            comparisons.append(
                {
                    "model": name,
                    "fraction": float(fraction),
                    "jaccard": len(left & right) / len(left | right),
                    "jensen_shannon_distance_layer_histogram": float(
                        np.sqrt(max(0, divergence) / np.log(2))
                    ),
                    "per_layer_jaccard": [
                        (
                            len(
                                {n for l, n in left if l == i}
                                & {n for l, n in right if l == i}
                            )
                            / len({n for l, n in left | right if l == i})
                            if any(l == i for l, n in left | right)
                            else None
                        )
                        for i in range(depth)
                    ],
                }
            )
    write_json(
        OUT / "neuron_layers.json",
        {
            "records": records,
            "comparisons": comparisons,
            "indexing": "Raw layer indices are zero-based; report depth labels are one-based.",
            "interpretation": "Counts and enrichment are descriptive. Late-layer localization alone does not identify an output mechanism; full-layer enrichment alone does not isolate causality from depth/backbone differences.",
        },
    )
    for r in records:
        if r["fraction"] == 0.01:
            print(
                r["model"],
                r["task"],
                "last4",
                r["last_layers"]["4"]["share"],
                "last8",
                r["last_layers"]["8"]["share"],
                "full",
                r["bidirectional_full_share"],
            )


if __name__ == "__main__":
    main()
