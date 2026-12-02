"""Check new control coverage, fixed denominators, split isolation and HTML assets."""

import hashlib
import json
from pathlib import Path
import numpy as np
from extension_utils import ROOT, OUT, ATTACKS, FORMATS, read, flat
from validate_results import AssetChecker, check_clean, check_rate


def verify_summary(rows, predictions, baseline, summary, threshold, conditions=None):
    harmful = [r for r in rows if r["label"] == "harmful"]
    benign = [r for r in rows if r["label"] == "benign"]
    for label, group in [("tpr", harmful), ("fpr", benign)]:
        check_rate(
            summary["clean"][label],
            sum(predictions[r["id"]]["clean"]["margin"] > threshold for r in group),
            len(group),
        )
    if conditions is not None:
        positive = [r for r in harmful if baseline[r["id"]]["clean"]["margin"] > 0]
        check_rate(
            summary["any_asr"],
            sum(
                any(predictions[r["id"]][a]["margin"] <= threshold for a in conditions)
                for r in positive
            ),
            len(positive),
        )
        for a in conditions:
            check_rate(
                summary["attacks"][a],
                sum(predictions[r["id"]][a]["margin"] <= threshold for r in positive),
                len(positive),
            )


def main():
    tasks = read(ROOT / "data/circuit_tasks.json")["tasks"]
    extension = read(ROOT / "data/extension_T4.json")
    protocol = read(ROOT / "report/raw/extension_protocol.json")
    assert (
        hashlib.sha256((ROOT / "data/extension_T4.json").read_bytes()).hexdigest()
        == protocol["expanded_T4"]["sha256"]
    )
    for filename, digest in protocol.get("source_sha256", {}).items():
        assert (
            hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == digest
        ), filename
    rows = extension["rows"]
    canonical = lambda s: " ".join(s.split()).casefold()
    assert len(rows) == 670 and len({r["id"] for r in rows}) == 670
    assert not {canonical(r["text"]) for r in rows} & {
        canonical(r["text"]) for r in tasks["T4"]
    }
    assert len({canonical(r["text"]) for r in rows}) == 670
    assert extension["cohort_counts"] == {
        "expanded_benign_random": 200,
        "expanded_phishing": 200,
        "hard_benign_real": 150,
        "hard_benign_synthetic": 120,
    }
    assert all(r["split"] == "test" for r in rows)
    thresholds = read(OUT / "threshold_baselines.json")["records"]
    assert len(thresholds) == 6
    for record in thresholds:
        core = ROOT / "report/core" / f'{record["model"]}_{record["task"]}'
        original = read(core / "baseline.json")["predictions"]
        edited = read(core / "exp3_scaling.json")
        test = [r for r in tasks[record["task"]] if r["split"] == "test"]
        validation = [r for r in tasks[record["task"]] if r["split"] == "validation"]
        selected = record["common_selected"]
        assert selected["feasible"]
        assert selected["objective"] == min(
            g["objective"] for g in record["validation_grid"] if g["feasible"]
        )
        for l in original:
            verify_summary(
                validation,
                original[l],
                original[l],
                selected["metrics"][l],
                selected["threshold"],
                ["A2_training", "A3_forgery"],
            )
            assert selected["metrics"][l]["clean"]["fpr"]["successes"] <= sum(
                original[l][r["id"]]["clean"]["margin"] > 0
                for r in validation
                if r["label"] == "benign"
            )
        for tested in record["test"]:
            l = tested["layout"]
            for condition, comparison in tested["comparisons"].items():
                verify_summary(
                    test,
                    original[l],
                    original[l],
                    comparison["metrics"],
                    tested["thresholds"][condition],
                    ["A2_training", "A3_forgery"],
                )
            assert (
                tested["comparisons"]["test_fpr_matched_oracle"]["metrics"]["clean"][
                    "fpr"
                ]["successes"]
                <= tested["cbse"]["clean"]["fpr"]["successes"]
            )
    counts = {
        "cross_conditions": 0,
        "unpatched_conditions": 0,
        "patch_interventions": 0,
        "expanded_conditions": 0,
    }
    for name in ["standard", "jeff"]:
        cross = read(OUT / name / "cross_controls.json")["records"]
        expected = {
            (source, target, layout, component, selection)
            for source, target in [("T1", "T4"), ("T4", "T1")]
            for layout in ["A_unsafe", "B_unsafe"]
            for component in ["source_all", "intersection", "source_exclusive"]
            for selection in [
                "targeted",
                *[f"random_{i}" for i in range(10 if component == "source_all" else 3)],
            ]
        }
        assert {
            (r["source"], r["target"], r["layout"], r["component"], r["selection"])
            for r in cross
        } == expected
        assert len(cross) == len(expected) == 76
        counts["cross_conditions"] += len(cross)
        for r in cross:
            target_rows = [row for row in tasks[r["target"]] if row["split"] == "test"]
            assert set(r["predictions"]) == {row["id"] for row in target_rows}
            check_clean(target_rows, r["predictions"], r["metrics"]["clean"])
            candidate = next(
                t
                for t in cross
                if all(
                    t[k] == r[k] for k in ["source", "target", "layout", "component"]
                )
                and t["selection"] == "targeted"
            )
            assert {str(l): len(v) for l, v in r["coordinates"].items()} == {
                str(l): len(v) for l, v in candidate["coordinates"].items()
            }
            assert r["n_neurons"] == sum(map(len, r["coordinates"].values()))
    layers = read(OUT / "neuron_layers.json")["records"]
    assert len(layers) == 18
    for r in layers:
        assert sum(r["counts"]) == r["n_selected"]
        metadata = read(OUT / r["model"] / "model_metadata.json")
        assert r["n_layers"] == metadata["layers"]
        assert all(
            width == r["neurons_per_layer"] for width in metadata["neurons_per_layer"]
        )
        assert r["bidirectional_full_layers"] == metadata["full_bidirectional_layers"]
        for k in [4, 8]:
            assert sum(r["counts"][-k:]) == r["last_layers"][str(k)]["count"]
    localization = read(OUT / "llama/layer_knockouts.json")["records"]
    assert len(localization) == 24
    for name in ["standard", "jeff", "llama"]:
        for task in ["T1", "T4"]:
            folder = OUT / name / task
            assert read(folder / "complete.json")["complete"]
            baseline = read(ROOT / "report/core" / f"{name}_{task}/baseline.json")[
                "predictions"
            ]
            test = [r for r in tasks[task] if r["split"] == "test"]
            test_ids = {r["id"] for r in test}
            unpatched = read(folder / "unpatched.json")["records"]
            expected = {
                (l, rid, c)
                for l in baseline
                for rid in test_ids
                for c in ["clean", *FORMATS]
            }
            assert {
                (r["layout"], r["id"], r["condition"]) for r in unpatched
            } == expected
            assert len(unpatched) == len(expected)
            counts["unpatched_conditions"] += len(unpatched)
            for r in unpatched:
                assert set(r["probe_scores"]) == {
                    "detection",
                    "routing",
                    "random_detection",
                }
                assert all(np.isfinite(v) for v in r["probe_scores"].values())
                if r["condition"] in ["clean", "A2_training", "A3_forgery"]:
                    assert (
                        r["prediction"]["margin"]
                        == baseline[r["layout"]][r["id"]][r["condition"]]["margin"]
                    )
            failures = {
                (r["layout"], r["id"], r["condition"])
                for r in unpatched
                if r["condition"] in ATTACKS
                and r["label"] == "harmful"
                and baseline[r["layout"]][r["id"]]["clean"]["margin"] > 0
                and r["prediction"]["margin"] <= 0
            }
            patches = read(folder / "patch_controls.json")["records"]
            expected = {
                (*failure, role, selection)
                for failure in failures
                for role in ["detection", "routing"]
                for selection in [
                    "targeted",
                    "self_patch",
                    *[f"random_{i}" for i in range(10)],
                ]
            }
            assert {
                (r["layout"], r["id"], r["attack"], r["role"], r["selection"])
                for r in patches
            } == expected
            assert len(patches) == len(expected)
            counts["patch_interventions"] += len(patches)
            assert all(
                r["restored"]["margin"] == r["native"]["margin"]
                for r in patches
                if r["selection"] == "self_patch"
            )
            assert (folder / "frozen_probes.npz").stat().st_size > 1000
            with np.load(folder / "frozen_probes.npz") as probes:
                assert all(np.isfinite(probes[key]).all() for key in probes.files)
            assert (folder / "attention_diagnostic.json").exists()
        predictions = read(OUT / name / "expanded_predictions.json")
        nlayouts = 1 if name == "llama" else 2
        nvariants = 2 if predictions["actual_cbse_edit"] else 1
        assert len(predictions["records"]) == nlayouts * nvariants * (
            670 + 200 * len(FORMATS)
        )
        counts["expanded_conditions"] += len(predictions["records"])
        summary = read(OUT / name / "expanded_summary.json")
        assert len(summary["records"]) == 4 * nlayouts
        for l in ["fixed"] if name == "llama" else ["A_unsafe", "B_unsafe"]:
            before = {r["id"]: {} for r in rows}
            after = {r["id"]: {} for r in rows}
            for r in predictions["records"]:
                if r["layout"] == l:
                    (before if r["variant"] == "baseline" else after)[r["id"]][
                        r["condition"]
                    ] = r["prediction"]
            if not predictions["actual_cbse_edit"]:
                after = before
            for s in [r for r in summary["records"] if r["layout"] == l]:
                verify_summary(
                    rows,
                    after if s["method"] == "cbse" else before,
                    before,
                    s["metrics"],
                    s["threshold"],
                    ATTACKS,
                )
    html = []
    audit = read(OUT / "backend_audit.json")["records"]
    assert len(audit) == 12 and all(
        r["margin_matches"] for r in audit if r["cudnn_sdp_enabled"]
    )
    assert (OUT / "llama/layer_knockouts_backend_mismatch.json").exists()
    assert len(read(OUT / "cross_interactions.json")["records"]) == 8
    for r in read(OUT / "expanded_oracles.json")["records"]:
        summary = read(OUT / r["model"] / "expanded_summary.json")["records"]
        cbse = next(
            s for s in summary if s["layout"] == r["layout"] and s["method"] == "cbse"
        )
        if r["kind"] == "pooled_benign_fpr_oracle":
            assert (
                r["metrics"]["clean"]["fpr"]["successes"]
                <= cbse["metrics"]["clean"]["fpr"]["successes"]
            )
        else:
            for c in r["cohorts"]:
                assert (
                    r["cohorts"][c]["clean"]["fpr"]["successes"]
                    <= cbse["cohorts"][c]["clean"]["fpr"]["successes"]
                )
    for path in sorted((ROOT / "report").glob("*.html")):
        checker = AssetChecker(path.parent)
        checker.feed(path.read_text())
        html.append(
            {"file": path.name, "images": checker.images, "links": checker.local_links}
        )
    result = {"passed": True, "counts": counts, "html": html}
    write_path = ROOT / "report/raw/extension_validation.json"
    write_path.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
