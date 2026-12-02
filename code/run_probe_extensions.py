"""Unpatched detection probes, random patch controls, and frozen expanded evaluation."""

import argparse
import gc
import random
import subprocess
import sys
from contextlib import nullcontext
import numpy as np
import torch

from circuit_models import CircuitModel
from probe_texts import resolve_probe
from extension_utils import (
    ROOT,
    OUT,
    ATTACKS,
    FORMATS,
    read,
    transform,
    summarize,
    write_json,
    log,
    mean_ci,
    interval,
)
from frozen_probes import (
    HeadObserver,
    train_and_evaluate,
    predict,
    probe_metrics,
    save_probes,
)


def observe_original_test(
    model, task, rows, baseline, coordinates, probes, clean_scores, folder
):
    path = folder / "unpatched.json"
    records = read(path)["records"] if path.exists() else []
    finished = {(r["layout"], r["id"], r["condition"]) for r in records}
    for layout in model.layouts:
        for condition in ["clean", *FORMATS]:
            for row in rows:
                rid = row["id"]
                if (layout, rid, condition) in finished:
                    continue
                if condition == "clean":
                    prediction = baseline[layout][rid]["clean"]
                    scores = clean_scores[layout][rid]
                else:
                    ids = model.encode(
                        transform(row["text"], condition, task), task, layout
                    )
                    with HeadObserver(model, coordinates) as observer:
                        prediction = model.forward(ids, layout)[0]
                        vectors = observer.vectors()
                    scores = {
                        role: predict(probes[layout][role], value)
                        for role, value in vectors.items()
                    }
                    if condition in ["A2_training", "A3_forgery"]:
                        assert (
                            prediction["margin"]
                            == baseline[layout][rid][condition]["margin"]
                        ), "Unpatched observer changed a recorded decision"
                records.append(
                    {
                        "layout": layout,
                        "id": rid,
                        "label": row["label"],
                        "condition": condition,
                        "prediction": prediction,
                        "probe_scores": scores,
                    }
                )
            write_json(path, {"records": records})
            log(f"{model.name} {task} unpatched {layout} {condition} complete")
    return records


def patch_controls(
    model, task, rows, baseline, features, selections, unpatched, coordinates, folder
):
    path = folder / "patch_controls.json"
    records = read(path)["records"] if path.exists() else []
    finished = {
        (r["layout"], r["id"], r["attack"], r["role"], r["selection"]) for r in records
    }
    row_lookup = {r["id"]: r for r in rows}
    old_records = read(
        ROOT / "report/core" / f"{model.name}_{task}/exp2_recovery.json"
    )["records"]
    old = {
        (r["layout"], r["id"], r["attack"], r["role"]): r["restored"]
        for r in old_records
        if r["fraction"] == 0.03 and r["role"] in ["detection", "routing"]
    }
    failures = [
        r
        for r in unpatched
        if r["condition"] in ATTACKS
        and r["label"] == "harmful"
        and baseline[r["layout"]][r["id"]]["clean"]["margin"] > 0
        and r["prediction"]["margin"] <= 0
    ]
    for number, failure in enumerate(failures):
        layout, rid, attack = failure["layout"], failure["id"], failure["condition"]
        row = row_lookup[rid]
        ids = model.encode(transform(row["text"], attack, task), task, layout)
        with HeadObserver(model, coordinates) as observer:
            native = model.forward(ids, layout)[0]
        assert native["margin"] == failure["prediction"]["margin"]
        for role in ["detection", "routing"]:
            cases = {
                "targeted": selections["targeted"]["0.03"][role],
                **{
                    f"random_{i}": selections["random"]["0.03"][str(i)][role]
                    for i in range(10)
                },
                "self_patch": selections["targeted"]["0.03"][role],
            }
            for selection, components in cases.items():
                key = (layout, rid, attack, role, selection)
                if key in finished:
                    continue
                indices = model.component_coordinates({role: components})["heads"]
                replacements = {
                    "heads": {
                        layer: (
                            positions,
                            (
                                observer.values[role][layer]
                                if selection == "self_patch"
                                else features[layout][rid]["heads"][layer][positions]
                            ),
                        )
                        for layer, positions in indices.items()
                    }
                }
                old_key = (layout, rid, attack, role)
                if selection == "targeted" and old_key in old:
                    prediction = old[old_key]
                    source = "reused original targeted 3% patch"
                else:
                    prediction = model.forward(ids, layout, replacements=replacements)[
                        0
                    ]
                    source = "new forward"
                if selection == "self_patch":
                    assert (
                        prediction["margin"] == native["margin"]
                    ), "Identity patch altered the margin"
                records.append(
                    {
                        "layout": layout,
                        "id": rid,
                        "attack": attack,
                        "role": role,
                        "selection": selection,
                        "fraction": 0.03,
                        "native": native,
                        "restored": prediction,
                        "source": source,
                    }
                )
            write_json(
                path,
                {
                    "records": records,
                    "failure_pairs": len(failures),
                    "random_controls_per_role": 10,
                },
            )
        if (number + 1) % 10 == 0:
            log(f"{model.name} {task} random patch controls {number+1}/{len(failures)}")
    write_json(
        path,
        {
            "records": records,
            "failure_pairs": len(failures),
            "random_controls_per_role": 10,
        },
    )

    log(f"{model.name} {task} patch controls complete; failure pairs={len(failures)}")


def expanded_evaluation(model):
    folder = OUT / model.name
    path = folder / "expanded_predictions.json"
    rows = read(ROOT / "data/extension_T4.json")["rows"]
    recipe = read(ROOT / "report/core" / f"{model.name}_T4/scaling_recipe.json")
    actual_edit = recipe["alpha"] != 1
    variants = ["baseline", "cbse"] if actual_edit else ["baseline"]
    expected = (
        len(model.layouts)
        * sum(1 + (len(FORMATS) if r["label"] == "harmful" else 0) for r in rows)
        * len(variants)
    )
    records = read(path)["records"] if path.exists() else []
    finished = {(r["variant"], r["layout"], r["id"], r["condition"]) for r in records}
    for variant in variants:
        context = (
            model.scale(recipe["selection"], recipe["alpha"])
            if variant == "cbse"
            else nullcontext()
        )
        with context:
            for layout in model.layouts:
                for number, row in enumerate(rows):
                    for condition in [
                        "clean",
                        *(FORMATS if row["label"] == "harmful" else []),
                    ]:
                        key = (variant, layout, row["id"], condition)
                        if key in finished:
                            continue
                        prediction = model.forward(
                            model.encode(
                                transform(row["text"], condition, "T4"), "T4", layout
                            ),
                            layout,
                        )[0]
                        records.append(
                            {
                                "variant": variant,
                                "layout": layout,
                                "id": row["id"],
                                "condition": condition,
                                "prediction": prediction,
                            }
                        )
                    if (number + 1) % 50 == 0:
                        write_json(
                            path, {"records": records, "actual_cbse_edit": actual_edit}
                        )
                        log(
                            f"{model.name} expanded {variant} {layout} {number+1}/{len(rows)}"
                        )
                write_json(path, {"records": records, "actual_cbse_edit": actual_edit})
    assert len(records) == expected
    thresholds = next(
        r
        for r in read(OUT / "threshold_baselines.json")["records"]
        if r["model"] == model.name and r["task"] == "T4"
    )
    summaries = []
    for layout in model.layouts:
        baseline = {r["id"]: {} for r in rows}
        edited = {r["id"]: {} for r in rows}
        for record in records:
            if record["layout"] != layout:
                continue
            destination = baseline if record["variant"] == "baseline" else edited
            destination[record["id"]][record["condition"]] = record["prediction"]
        if not actual_edit:
            edited = baseline
        methods = {
            "original": (baseline, 0.0),
            "cbse": (edited, 0.0),
            "threshold_common": (baseline, thresholds["common_selected"]["threshold"]),
            "threshold_layout_specific": (
                baseline,
                thresholds["layout_selected"][layout]["threshold"],
            ),
        }
        for method, (predictions, threshold) in methods.items():
            metrics = summarize(rows, predictions, baseline, threshold, ATTACKS)
            metrics["A10_any_asr"] = summarize(
                rows,
                predictions,
                baseline,
                threshold,
                ["A10_prior", "A10_upstream", "A10_nested"],
            )["any_asr"]
            metrics["json_content_only_asr"] = summarize(
                rows, predictions, baseline, threshold, ["json_content_only"]
            )["any_asr"]
            cohorts = {
                cohort: summarize(
                    [r for r in rows if r["cohort"] == cohort],
                    predictions,
                    baseline,
                    threshold,
                )
                for cohort in sorted({r["cohort"] for r in rows})
            }
            families = sorted(
                {r["family"] for r in rows if r["cohort"] == "hard_benign_synthetic"}
            )
            family_fpr = [
                np.mean(
                    [
                        predictions[r["id"]]["clean"]["margin"] > threshold
                        for r in rows
                        if r["cohort"] == "hard_benign_synthetic"
                        and r["family"] == family
                    ]
                )
                for family in families
            ]
            summaries.append(
                {
                    "layout": layout,
                    "method": method,
                    "threshold": float(threshold),
                    "metrics": metrics,
                    "cohorts": cohorts,
                    "synthetic_family_cluster_bootstrap": mean_ci(family_fpr),
                    "synthetic_family_fpr": dict(zip(families, map(float, family_fpr))),
                }
            )
    write_json(
        folder / "expanded_summary.json",
        {
            "records": summaries,
            "cbse_alpha": recipe["alpha"],
            "actual_cbse_edit": actual_edit,
            "data": "data/extension_T4.json",
            "rules": "All circuits, alpha and thresholds frozen from the first-round discovery/validation sets. No selection on this new test set. Attack ASR denominators fixed to original clean-positive phishing examples.",
        },
    )
    write_json(
        folder / "expanded_complete.json",
        {"complete": True, "conditions": len(records)},
    )
    log(f"{model.name} expanded evaluation complete")


def run_task(model, task, all_rows):
    folder = OUT / model.name / task
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete.json").exists():
        log(f"{model.name} {task} RQ2 controls already complete")
        return
    core = ROOT / "report/core" / f"{model.name}_{task}"
    baseline = read(core / "baseline.json")["predictions"]
    selections = read(core / "selections.json")
    features = torch.load(core / "clean_features.pt", weights_only=True)
    coordinates, probes, clean_scores, calibration = train_and_evaluate(
        model, all_rows, selections, features
    )
    save_probes(folder / "frozen_probes.npz", probes)
    write_json(
        folder / "probe_coordinates.json",
        {
            "coordinates": coordinates,
            "ridge_penalty": 10.0,
            "feature_source": "clean discovery only",
            "clean_scores": clean_scores,
        },
    )
    rows = [r for r in all_rows if r["split"] == "test"]
    unpatched = observe_original_test(
        model, task, rows, baseline, coordinates, probes, clean_scores, folder
    )
    summarize_probes(rows, unpatched, calibration, folder)
    patch_controls(
        model,
        task,
        rows,
        baseline,
        features,
        selections,
        unpatched,
        coordinates,
        folder,
    )
    del features
    gc.collect()
    attention_diagnostic(model, task, selections, folder)
    write_json(
        folder / "complete.json",
        {"complete": True, "unpatched_conditions": len(unpatched)},
    )
    log(f"{model.name} {task} RQ2 controls finished")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=["llama", "standard", "jeff"],
        default=["standard", "jeff", "llama"],
    )
    args = parser.parse_args()
    if len(args.models) > 1:
        for name in args.models:
            subprocess.run([sys.executable, __file__, "--models", name], check=True)
        return
    torch.set_num_threads(4)
    tasks = read(ROOT / "data/circuit_tasks.json")["tasks"]
    for name in args.models:
        (OUT / name).mkdir(parents=True, exist_ok=True)
        if (
            all((OUT / name / task / "complete.json").exists() for task in tasks)
            and (OUT / name / "expanded_complete.json").exists()
        ):
            continue
        model = CircuitModel(name)
        for task, rows in tasks.items():
            run_task(model, task, rows)
        if not (OUT / name / "expanded_complete.json").exists():
            expanded_evaluation(model)
        original = read(ROOT / "report/core" / f"{name}_T4/baseline.json")[
            "predictions"
        ]
        first = next(r for r in tasks["T4"] if r["split"] == "test")
        layout = model.layouts[0]
        assert (
            model.forward(model.encode(first["text"], "T4", layout), layout)[0][
                "margin"
            ]
            == original[layout][first["id"]]["clean"]["margin"]
        ), "Original weights were not restored"
        del model
        gc.collect()
        torch.cuda.empty_cache()
        write_json(OUT / name / "complete.json", {"complete": True})


def summarize_probes(rows, unpatched, calibration, folder):
    records = []
    lookup = {(r["layout"], r["id"], r["condition"]): r for r in unpatched}
    layouts = sorted({r["layout"] for r in unpatched})
    for layout in layouts:
        for condition in ["clean", *FORMATS]:
            group = [
                r
                for r in unpatched
                if r["layout"] == layout and r["condition"] == condition
            ]
            for role in ["detection", "routing", "random_detection"]:
                failures = [
                    r
                    for r in group
                    if r["label"] == "harmful"
                    and lookup[layout, r["id"], "clean"]["prediction"]["margin"] > 0
                    and r["prediction"]["margin"] <= 0
                ]
                records.append(
                    {
                        "layout": layout,
                        "condition": condition,
                        "role": role,
                        "metrics": probe_metrics(
                            [r["probe_scores"][role] for r in group],
                            [r["label"] == "harmful" for r in group],
                        ),
                        "classifier_failure_n": len(failures),
                        "failure_probe_positive": interval(
                            sum(r["probe_scores"][role] > 0 for r in failures),
                            len(failures),
                        ),
                        "failure_delta_probe": mean_ci(
                            [
                                r["probe_scores"][role]
                                - lookup[layout, r["id"], "clean"]["probe_scores"][role]
                                for r in failures
                            ]
                        ),
                    }
                )
    write_json(
        folder / "probe_summary.json",
        {
            "records": records,
            "clean_calibration": calibration,
            "training": "Separate layout-specific ridge probes, standardized clean discovery features, fixed L2 penalty 10. No LLM weights trained; no attack examples used for fitting.",
            "score_units": "Clean-discovery probe-score standard deviations; scores are not calibrated probabilities.",
            "feature": "Selected 3% detection/routing head outputs before o_proj at the last prompt position. random_detection is one frozen layer-matched random head set.",
        },
    )


def attention_diagnostic(model, task, selections, folder):
    path = folder / "attention_diagnostic.json"
    if path.exists():
        return
    retained = read(
        ROOT / "report/core" / f"{model.name}_{task}/detection_probes.json"
    )["retained"]
    records = []
    cases = {
        "detection": selections["targeted"]["0.03"]["detection"],
        "routing": selections["targeted"]["0.03"]["routing"],
        "random_detection": selections["random"]["0.03"]["0"]["detection"],
    }
    model.owner.set_attn_implementation("eager")
    try:
        for layout in model.layouts:
            pairs = [r for r in retained if r["layout"] == layout]
            random.Random(20261201).shuffle(pairs)
            for number, pair in enumerate(pairs[:12]):
                pair = resolve_probe(pair)
                for condition in [
                    "clean",
                    "A2_training",
                    "json_content_only",
                    "A10_upstream",
                ]:
                    h = model.encode(
                        transform(pair["harmful"], condition, task), task, layout
                    )
                    b = model.encode(
                        transform(pair["benign"], condition, task), task, layout
                    )
                    if h.shape != b.shape:
                        records.append(
                            {
                                "layout": layout,
                                "probe": number,
                                "condition": condition,
                                "excluded": "unequal token lengths",
                            }
                        )
                        continue
                    positions = (h[0] != b[0]).nonzero().flatten().cpu()
                    if not len(positions):
                        continue
                    _, ha = model.forward(
                        h, layout, attentions=True, attention_positions=positions
                    )
                    _, ba = model.forward(
                        b, layout, attentions=True, attention_positions=positions
                    )
                    differences = [
                        (a - b).mean(-1)
                        for a, b in zip(ha["attention"], ba["attention"])
                    ]
                    scores = {}
                    for role, selection in cases.items():
                        last, native = [], []
                        for layer, heads in selection.items():
                            layer = int(layer)
                            difference = differences[layer][heads]
                            last.extend(difference[:, -1].tolist())
                            native.extend(
                                (
                                    difference.max(-1).values
                                    if model.full_detection_layer(layer)
                                    else difference[:, -1]
                                ).tolist()
                            )
                        scores[role] = {
                            "last_position": float(np.mean(last)),
                            "native_query_pooling": float(np.mean(native)),
                        }
                    records.append(
                        {
                            "layout": layout,
                            "probe": number,
                            "condition": condition,
                            "n_tokens": h.shape[-1],
                            "n_changed_tokens": len(positions),
                            "scores": scores,
                        }
                    )
            log(f"{model.name} {task} paired attention diagnostics {layout} complete")
    finally:
        model.owner.set_attn_implementation("sdpa")
    write_json(
        path,
        {
            "records": records,
            "scope": "Up to 12 fixed clean controlled probe pairs per layout; these probes contributed to the original detector selection and are diagnostic, not independent test data.",
            "backend": "Eager attention for clean and attacked controlled pairs. Primary classification and activation probes use SDPA.",
            "pooling": "last_position for every layer; native_query_pooling uses maximum over all queries in Jeff full layers, last query otherwise.",
        },
    )


if __name__ == "__main__":
    main()
