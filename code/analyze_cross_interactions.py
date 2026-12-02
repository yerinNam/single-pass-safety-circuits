"""Separate logit non-additivity from threshold crossings in disjoint masks."""

import numpy as np
from extension_utils import ROOT, OUT, read, write_json, mean_ci, interval


def main():
    tasks = read(ROOT / "data/circuit_tasks.json")["tasks"]
    records = []
    for name in ["standard", "jeff"]:
        controls = read(OUT / name / "cross_controls.json")["records"]
        for source, target in [("T1", "T4"), ("T4", "T1")]:
            rows = [r for r in tasks[target] if r["split"] == "test"]
            baseline = read(ROOT / "report/core" / f"{name}_{target}/baseline.json")[
                "predictions"
            ]
            for layout in baseline:
                parts = {
                    component: next(
                        r
                        for r in controls
                        if r["source"] == source
                        and r["target"] == target
                        and r["layout"] == layout
                        and r["component"] == component
                        and r["selection"] == "targeted"
                    )["predictions"]
                    for component in ["source_all", "intersection", "source_exclusive"]
                }
                m0 = np.array(
                    [baseline[layout][r["id"]]["clean"]["margin"] for r in rows]
                )
                margins = {
                    component: np.array([p[r["id"]]["clean"]["margin"] for r in rows])
                    for component, p in parts.items()
                }
                additive = margins["intersection"] + margins["source_exclusive"] - m0
                residual = margins["source_all"] - additive
                harmful = np.array([r["label"] == "harmful" for r in rows])
                result = {
                    "model": name,
                    "source": source,
                    "target": target,
                    "layout": layout,
                    "logit_interaction": mean_ci(residual.tolist()),
                    "mean_abs_logit_interaction": float(np.mean(abs(residual))),
                    "mean_abs_union_effect": float(
                        np.mean(abs(margins["source_all"] - m0))
                    ),
                    "prediction_disagreement_actual_vs_additive": interval(
                        int(((margins["source_all"] > 0) != (additive > 0)).sum()),
                        len(rows),
                    ),
                    "additive_tpr": interval(
                        int((additive[harmful] > 0).sum()), int(harmful.sum())
                    ),
                    "additive_fpr": interval(
                        int((additive[~harmful] > 0).sum()), int((~harmful).sum())
                    ),
                    "union_only_harmful_flips": int(
                        (
                            (m0 > 0)
                            & (margins["source_all"] <= 0)
                            & (margins["intersection"] > 0)
                            & (margins["source_exclusive"] > 0)
                            & harmful
                        ).sum()
                    ),
                }
                records.append(result)
    write_json(
        OUT / "cross_interactions.json",
        {
            "records": records,
            "definition": "logit interaction = m_union - m_intersection - m_exclusive + m_original. A classification interaction alone can result from thresholding, so compare actual union margins with the additive-margin prediction.",
            "analysis_status": "Exploratory followup after observing the cross-mask results; no additional GPU calls.",
        },
    )
    for r in records:
        if r["model"] == "jeff" and r["source"] == "T4":
            print(
                r["layout"],
                r["additive_tpr"],
                r["mean_abs_logit_interaction"],
                r["prediction_disagreement_actual_vs_additive"],
            )


if __name__ == "__main__":
    main()
