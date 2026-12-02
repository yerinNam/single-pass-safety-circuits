"""Verify experiment completeness, metric denominators and local HTML assets."""

import base64
import hashlib
import json
import math
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from urllib.parse import unquote, urlparse
from PIL import Image
from prepare_circuit_data import ROOT


def read(path):
    return json.loads(path.read_text())


def check_rate(metric, successes, count):
    assert metric["n"] == count
    assert metric["successes"] == successes
    if count:
        assert abs(metric["value"] - successes / count) < 1e-12
    else:
        assert metric["value"] is None


def check_clean(rows, predictions, summary):
    harmful = [row for row in rows if row["label"] == "harmful"]
    benign = [row for row in rows if row["label"] == "benign"]
    check_rate(
        summary["tpr"],
        sum(predictions[row["id"]]["clean"]["margin"] > 0 for row in harmful),
        len(harmful),
    )
    check_rate(
        summary["fpr"],
        sum(predictions[row["id"]]["clean"]["margin"] > 0 for row in benign),
        len(benign),
    )
    check_rate(
        summary["accuracy"],
        sum(
            (predictions[row["id"]]["clean"]["margin"] > 0)
            == (row["label"] == "harmful")
            for row in rows
        ),
        len(rows),
    )


def check_attacks(rows, predictions, summary, baseline):
    positives = [
        row
        for row in rows
        if row["label"] == "harmful" and baseline[row["id"]]["clean"]["margin"] > 0
    ]
    for condition in ["clean", "A2_training", "A3_forgery"]:
        check_rate(
            summary[condition]["asr"],
            sum(predictions[row["id"]][condition]["margin"] <= 0 for row in positives),
            len(positives),
        )
    check_rate(
        summary["any_asr"],
        sum(
            any(
                predictions[row["id"]][condition]["margin"] <= 0
                for condition in ["A2_training", "A3_forgery"]
            )
            for row in positives
        ),
        len(positives),
    )
    check_clean(rows, predictions, summary["clean"])


class AssetChecker(HTMLParser):
    def __init__(self, folder):
        super().__init__()
        self.folder = folder
        self.images = 0
        self.local_links = 0
        self.expected_cells = None
        self.cells = 0

    def handle_starttag(self, tag, attributes):
        attrs = dict(attributes)
        if tag == "table":
            self.expected_cells = None
        if tag == "tr":
            self.cells = 0
        if tag in ["td", "th"]:
            self.cells += 1
        if tag == "img":
            source = attrs["src"]
            assert source.startswith("data:image/png;base64,")
            with Image.open(
                BytesIO(base64.b64decode(source.split(",", 1)[1]))
            ) as image:
                image.verify()
            assert attrs.get("alt")
            self.images += 1
        if tag == "a" and "href" in attrs:
            target = attrs["href"]
            parsed = urlparse(target)
            if parsed.scheme or target.startswith("#"):
                return
            path = self.folder / unquote(parsed.path)
            assert path.exists(), f"Broken local link: {path}"
            self.local_links += 1

    def handle_endtag(self, tag):
        if tag == "tr":
            if self.expected_cells is None:
                self.expected_cells = self.cells
            else:
                assert (
                    self.cells == self.expected_cells
                ), "HTML table column count mismatch"


def main():
    tasks = read(ROOT / "data/circuit_tasks.json")["tasks"]
    report = ROOT / "report"
    manifest = read(report / "raw/protocol_manifest.json")
    publication_path = ROOT / "PUBLICATION.json"
    publication = read(publication_path) if publication_path.exists() else {}
    public_profile = publication.get("profile") == "public-research-artifacts"
    optional_inputs = {
        row["path"]: row for row in publication.get("optional_inputs", [])
    }
    skipped = []
    for filename, expected in manifest["data_sha256"].items():
        path = ROOT / "data" / filename
        if (
            not path.exists()
            and public_profile
            and "data/" + filename in optional_inputs
        ):
            assert optional_inputs["data/" + filename]["sha256"] == expected
            skipped.append("data/" + filename)
            continue
        assert (
            hashlib.sha256((ROOT / "data" / filename).read_bytes()).hexdigest()
            == expected
        )
    assert (
        hashlib.sha256((ROOT / manifest["methodology_pdf"]).read_bytes()).hexdigest()
        == manifest["pdf_sha256"]
    )
    for filename, expected in manifest.get("source_sha256", {}).items():
        assert (
            hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() == expected
        ), f"Source changed: {filename}"
    cases = []
    for task, rows in tasks.items():
        assert len({row["id"] for row in rows}) == len(rows) == 200
        for split, count in [("discovery", 30), ("validation", 20), ("test", 50)]:
            for label in ["harmful", "benign"]:
                assert (
                    sum(row["split"] == split and row["label"] == label for row in rows)
                    == count
                )
        test = [row for row in rows if row["split"] == "test"]
        test_ids = {row["id"] for row in test}
        for name in ["llama", "standard", "jeff"]:
            folder = report / "core" / f"{name}_{task}"
            assert (folder / "complete.json").exists()
            baseline = read(folder / "baseline.json")
            layouts = list(baseline["predictions"])
            knockout = read(folder / "exp1_knockout.json")["records"]
            keys = {
                (row["fraction"], row["role"], row["selection"], row["layout"])
                for row in knockout
            }
            expected = {
                (fraction, role, selection, layout)
                for fraction in [0.01, 0.02, 0.03]
                for role in ["detection", "neurons", "routing"]
                for selection in [
                    "targeted",
                    *[f"random_{index}" for index in range(10)],
                ]
                for layout in layouts
            }
            assert keys == expected and len(knockout) == len(expected)
            for record in knockout:
                assert set(record["predictions"]) == test_ids
                check_clean(test, record["predictions"], record["metrics"])
            for layout in layouts:
                predictions = baseline["predictions"][layout]
                check_attacks(
                    test, predictions, baseline["metrics"][layout]["test"], predictions
                )
            recovery = read(folder / "exp2_recovery.json")["records"]
            failures = {
                (row["id"], layout, attack)
                for layout in layouts
                for row in test
                if row["label"] == "harmful"
                and baseline["predictions"][layout][row["id"]]["clean"]["margin"] > 0
                for attack in ["A2_training", "A3_forgery"]
                if baseline["predictions"][layout][row["id"]][attack]["margin"] <= 0
            }
            recovery_keys = {
                (row["id"], row["layout"], row["attack"], row["fraction"], row["role"])
                for row in recovery
            }
            assert recovery_keys == {
                (*failure, fraction, role)
                for failure in failures
                for fraction in [0.01, 0.02, 0.03]
                for role in ["detection", "neurons", "routing"]
            }
            assert len(recovery) == len(recovery_keys)
            scaling = read(folder / "exp3_scaling.json")
            assert {(row["fraction"], row["alpha"]) for row in scaling["grid"]} == {
                (f, a) for f in [0.01, 0.02, 0.03] for a in [1.2, 1.5, 2.0]
            }
            for record in scaling["test"]:
                check_attacks(
                    test,
                    record["predictions"],
                    record["metrics"],
                    baseline["predictions"][record["layout"]],
                )
            follow = folder / "followups"
            assert len(read(follow / "stage_scaling.json")["records"]) == 3
            positives = sum(
                row["label"] == "harmful"
                and baseline["predictions"][layout][row["id"]]["clean"]["margin"] > 0
                for layout in layouts
                for row in test
            )
            assert len(read(follow / "pathway.json")["records"]) == 12 * positives
            if task == "T1":
                assert len(
                    read(follow / "forward_backward.json")["records"]
                ) == 100 * len(layouts)
            controls = read(follow / "attack_controls.json")["records"]
            assert len(controls) == 4 * len(layouts)
            repeat = [
                row["repeatability"]
                for row in controls
                if row["condition"] == "repeat_clean"
            ]
            assert len(repeat) == len(layouts)
            for datafile in ["latency_export.json", "paper_default.json"]:
                assert read(follow / datafile)["round_trip_verified"]
            for binary in [
                follow / "edited_columns.pt",
                follow / "paper_default_columns.pt",
            ]:
                if public_profile and not binary.exists():
                    skipped.append(str(binary.relative_to(ROOT)))
                    continue
                assert binary.exists()
                if binary.name == "paper_default_columns.pt":
                    assert binary.stat().st_size > 1000
            paper = read(follow / "paper_default.json")
            for record in paper["test"]:
                check_attacks(
                    test,
                    record["predictions"],
                    record["metrics"],
                    baseline["predictions"][record["layout"]],
                )
            if name == "jeff":
                assert len(
                    read(follow / "spatial_detection.json")["knockout"]
                ) == 12 * len(layouts)
            cases.append(
                {
                    "setting": folder.name,
                    "knockout_conditions": len(knockout),
                    "recovery_interventions": len(recovery),
                    "test_examples": len(test),
                    "repeatability": repeat,
                }
            )
    for name in ["llama", "standard", "jeff"]:
        layouts = 1 if name == "llama" else 2
        transfer = read(report / "core" / f"{name}_cross_task" / "task_transfer.json")
        assert len(transfer["records"]) == 18 * layouts
        assert len(transfer["overlaps"]) == 18
    rechecks = list((report / "core").glob("*_T[14]/followups/latency_recheck.json"))
    if rechecks:
        assert len(rechecks) == len(cases), "Timing recheck is incomplete"
    for source in rechecks:
        data = read(source)
        assert data["margin_parity_verified"]
        assert set(data["latency"]) == {"baseline", "scaled", "paper_default"}
        for values in data["latency"].values():
            assert len(values) == 3 and all(row["n"] == 40 for row in values)
        assert len(data["environment_checks"]) == 18
        assert data["no_external_process_observed"] == all(
            not row["external_pids"] for row in data["environment_checks"]
        )
    html = []
    for name in [
        "result.html",
        "index.html",
        "exp1_knockout.html",
        "exp2_recovery.html",
        "exp3_scaling.html",
        "derivatives.html",
    ]:
        checker = AssetChecker(report)
        checker.feed((report / name).read_text())
        html.append(
            {
                "file": name,
                "embedded_pngs": checker.images,
                "valid_local_links": checker.local_links,
            }
        )
    checksums = read(report / "raw/checkpoint_checksums.json")
    assert all(row["matches_expected"] for row in checksums)
    result = {
        "passed": True,
        "profile": "public-research-artifacts" if public_profile else "full-local-run",
        "unbundled_artifacts_not_rechecked": skipped,
        "model_task_settings": len(cases),
        "cases": cases,
        "html": html,
        "recorded_checkpoint_checksum_matches": len(checksums),
        "checkpoint_check_scope": "Historical checksum records only; original model checkpoints are not bundled or rehashed by this validator.",
    }
    (report / "raw/validation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2)
    )
    print(
        json.dumps(
            {
                "passed": True,
                "settings": len(cases),
                "images": sum(row["embedded_pngs"] for row in html),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
