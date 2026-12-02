"""Layer-matched cross-task knockout controls and Llama layer localization."""

import argparse
import gc
import random
import subprocess
import sys
import numpy as np
import torch
from circuit_models import CircuitModel
from run_circuits import evaluate_condition, masks_for, random_components
from extension_utils import (
    OUT,
    ROOT,
    read,
    flat,
    grouped,
    summarize,
    direction_stats,
    write_json,
    log,
)


def cross(model, tasks):
    folder = OUT / model.name
    path = folder / "cross_controls.json"
    records = read(path)["records"] if path.exists() else []
    finished = {
        (r["source"], r["target"], r["layout"], r["component"], r["selection"])
        for r in records
    }
    selections = {
        task: read(ROOT / "report/core" / f"{model.name}_{task}/selections.json")
        for task in tasks
    }
    for source, target in [("T1", "T4"), ("T4", "T1")]:
        left = flat(selections[source]["targeted"]["0.01"]["neurons"])
        right = flat(selections[target]["targeted"]["0.01"]["neurons"])
        components = {
            "source_all": left,
            "intersection": left & right,
            "source_exclusive": left - right,
        }
        rows = [r for r in tasks[target] if r["split"] == "test"]
        baseline = read(ROOT / "report/core" / f"{model.name}_{target}/baseline.json")[
            "predictions"
        ]
        for component, coordinates in components.items():
            targeted = grouped(coordinates)
            controls = 10 if component == "source_all" else 3
            rng = random.Random(
                20261201
                + (0 if source == "T1" else 100)
                + (
                    0
                    if component == "source_all"
                    else 1000 if component == "intersection" else 2000
                )
            )
            cases = {"targeted": targeted}
            for seed in range(controls):
                cases[f"random_{seed}"] = random_components(
                    model, targeted, "neurons", rng
                )
            for selection, indices in cases.items():
                masks = masks_for(model, {"neurons": indices})
                for layout in model.layouts:
                    key = (source, target, layout, component, selection)
                    if key in finished:
                        continue
                    predictions = evaluate_condition(
                        model, rows, target, layout, masks=masks
                    )
                    records.append(
                        {
                            "source": source,
                            "target": target,
                            "layout": layout,
                            "fraction": 0.01,
                            "component": component,
                            "selection": selection,
                            "n_neurons": len(coordinates),
                            "coordinates": indices,
                            "metrics": summarize(rows, predictions),
                            "direction": direction_stats(
                                rows, predictions, baseline[layout], layout
                            ),
                            "predictions": predictions,
                        }
                    )
                    write_json(path, {"records": records})
            log(f"{model.name} cross {source}->{target} {component} finished")
    write_json(
        folder / "cross_complete.json", {"complete": True, "conditions": len(records)}
    )


def layer_localization(model, tasks):
    path = OUT / model.name / "layer_knockouts.json"
    records = read(path)["records"] if path.exists() else []
    finished = {(r["task"], r["band"], r["selection"]) for r in records}
    count = len(model.layers)
    for task, all_rows in tasks.items():
        selected = flat(
            read(ROOT / "report/core" / f"{model.name}_{task}/selections.json")[
                "targeted"
            ]["0.01"]["neurons"]
        )
        rows = [r for r in all_rows if r["split"] == "test"]
        bands = {
            "earlier": lambda l: l < count - 8,
            "penultimate_4": lambda l: count - 8 <= l < count - 4,
            "last_4": lambda l: l >= count - 4,
        }
        for band, accept in bands.items():
            targeted = grouped({(l, n) for l, n in selected if accept(l)})
            rng = random.Random(20261201)
            cases = {
                "targeted": targeted,
                **{
                    f"random_{s}": random_components(model, targeted, "neurons", rng)
                    for s in range(3)
                },
            }
            for selection, coordinates in cases.items():
                if (task, band, selection) in finished:
                    continue
                predictions = evaluate_condition(
                    model,
                    rows,
                    task,
                    "fixed",
                    masks=masks_for(model, {"neurons": coordinates}),
                )
                records.append(
                    {
                        "task": task,
                        "band": band,
                        "selection": selection,
                        "n_neurons": sum(map(len, coordinates.values())),
                        "coordinates": coordinates,
                        "metrics": summarize(rows, predictions),
                        "predictions": predictions,
                    }
                )
                write_json(path, {"records": records})
            log(f"Llama {task} layer localization {band} finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["standard", "jeff", "llama"],
        choices=["standard", "jeff", "llama"],
    )
    args = parser.parse_args()
    if len(args.models) > 1:
        for name in args.models:
            subprocess.run([sys.executable, __file__, "--models", name], check=True)
        return
    torch.set_num_threads(4)
    tasks = read(ROOT / "data/circuit_tasks.json")["tasks"]
    for name in args.models:
        folder = OUT / name
        folder.mkdir(parents=True, exist_ok=True)
        expected = 24 if name == "llama" else 76
        result_path = folder / (
            "layer_knockouts.json" if name == "llama" else "cross_controls.json"
        )
        if result_path.exists() and len(read(result_path)["records"]) == expected:
            log(f"{name} cross controls already complete")
            continue
        model = CircuitModel(name)
        layer_types = getattr(
            model.base.config, "layer_types", ["causal"] * len(model.layers)
        )
        write_json(
            folder / "model_metadata.json",
            {
                "layers": len(model.layers),
                "neurons_per_layer": [
                    b.mlp.down_proj.in_features for b in model.layers
                ],
                "head_dims": model.head_dims,
                "head_count": model.head_count,
                "layer_types": layer_types,
                "full_bidirectional_layers": [
                    i for i in range(len(model.layers)) if model.full_detection_layer(i)
                ],
            },
        )
        if name == "llama":
            layer_localization(model, tasks)
        else:
            cross(model, tasks)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
