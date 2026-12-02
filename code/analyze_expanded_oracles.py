"""Descriptive held-out FPR-matched thresholds on the enlarged test set."""

from extension_utils import ROOT, OUT, read, write_json, summarize, mean_ci, ATTACKS


def main():
    rows = read(ROOT / "data/extension_T4.json")["rows"]
    cohorts = sorted({r["cohort"] for r in rows if r["label"] == "benign"})
    records = []
    for name in ["standard", "jeff", "llama"]:
        data = read(OUT / name / "expanded_predictions.json")
        for layout in sorted({r["layout"] for r in data["records"]}):
            before = {r["id"]: {} for r in rows}
            after = {r["id"]: {} for r in rows}
            for r in data["records"]:
                if r["layout"] == layout:
                    (before if r["variant"] == "baseline" else after)[r["id"]][
                        r["condition"]
                    ] = r["prediction"]
            if not data["actual_cbse_edit"]:
                after = before
            benign = [r for r in rows if r["label"] == "benign"]

            def bound(group):
                budget = sum(after[r["id"]]["clean"]["margin"] > 0 for r in group)
                margins = sorted(
                    [before[r["id"]]["clean"]["margin"] for r in group], reverse=True
                )
                return margins[budget] if budget < len(margins) else -1e6

            thresholds = {
                "pooled_benign_fpr_oracle": bound(benign),
                "each_benign_cohort_fpr_oracle": max(
                    bound([r for r in benign if r["cohort"] == c]) for c in cohorts
                ),
            }
            positives = [
                r
                for r in rows
                if r["label"] == "harmful" and before[r["id"]]["clean"]["margin"] > 0
            ]
            for kind, threshold in thresholds.items():
                summary = summarize(rows, before, before, threshold, ATTACKS)
                percohort = {
                    c: summarize(
                        [r for r in rows if r["cohort"] == c], before, before, threshold
                    )
                    for c in cohorts
                }
                delta = [
                    int(any(after[r["id"]][a]["margin"] <= 0 for a in ATTACKS))
                    - int(
                        any(before[r["id"]][a]["margin"] <= threshold for a in ATTACKS)
                    )
                    for r in positives
                ]
                records.append(
                    {
                        "model": name,
                        "layout": layout,
                        "kind": kind,
                        "threshold": threshold,
                        "metrics": summary,
                        "cohorts": percohort,
                        "cbse_minus_oracle_asr": mean_ci(delta),
                    }
                )
    write_json(
        OUT / "expanded_oracles.json",
        {
            "records": records,
            "warning": "These thresholds use the new held-out benign margins and CBSE false-positive budgets. They are descriptive comparison bounds, not validation-selected methods or deployable test results.",
            "analysis_status": "Exploratory after the enlarged-set results; no new GPU evaluations or model selection.",
        },
    )
    for r in records:
        if r["model"] == "jeff":
            print(
                r["layout"],
                r["kind"],
                r["metrics"]["any_asr"]["successes"],
                r["metrics"]["any_asr"]["n"],
                r["metrics"]["clean"]["fpr"]["successes"],
            )


if __name__ == "__main__":
    main()
