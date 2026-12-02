"""Audit cuDNN SDPA state leakage; these outputs are excluded from task metrics."""

import torch
from circuit_models import CircuitModel
from extension_utils import ROOT, OUT, read, transform, write_json
from frozen_probes import HeadObserver


def main():
    torch.set_num_threads(4)
    model = CircuitModel("llama")
    rows = [
        r
        for r in read(ROOT / "data/circuit_tasks.json")["tasks"]["T1"]
        if r["split"] == "test"
    ][:3]
    baseline = read(ROOT / "report/core/llama_T1/baseline.json")["predictions"]["fixed"]
    selection = read(ROOT / "report/core/llama_T1/selections.json")["targeted"]["0.03"]
    coordinates = {
        role: model.component_coordinates({role: selection[role]})["heads"]
        for role in ["detection", "routing"]
    }
    records = []
    original = torch.backends.cuda.cudnn_sdp_enabled()
    try:
        for enabled in [True, False]:
            torch.backends.cuda.enable_cudnn_sdp(enabled)
            for row in rows:
                for condition in ["clean", "A2_training"]:
                    with HeadObserver(model, coordinates):
                        actual = model.forward(
                            model.encode(
                                transform(row["text"], condition, "T1"), "T1", "fixed"
                            ),
                            "fixed",
                        )[0]
                    expected = baseline[row["id"]][condition]
                    records.append(
                        {
                            "id": row["id"],
                            "condition": condition,
                            "cudnn_sdp_enabled": enabled,
                            "expected_margin": expected["margin"],
                            "actual_margin": actual["margin"],
                            "margin_matches": actual["margin"] == expected["margin"],
                            "verdict_matches": (actual["margin"] > 0)
                            == (expected["margin"] > 0),
                        }
                    )
    finally:
        torch.backends.cuda.enable_cudnn_sdp(original)
    write_json(
        OUT / "backend_audit.json",
        {
            "records": records,
            "note": "Diagnostic only. The official Jeff helper disables cuDNN SDPA process-wide. Run each architecture in a fresh subprocess to preserve the original model-specific backend defaults.",
        },
    )
    for enabled in [True, False]:
        group = [r for r in records if r["cudnn_sdp_enabled"] == enabled]
        print(
            enabled,
            "margin mismatches",
            sum(not r["margin_matches"] for r in group),
            "verdict mismatches",
            sum(not r["verdict_matches"] for r in group),
        )
    assert all(r["margin_matches"] for r in records if r["cudnn_sdp_enabled"])


if __name__ == "__main__":
    main()
