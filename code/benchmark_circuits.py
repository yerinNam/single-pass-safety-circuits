"""Repeat circuit timings with physical-GPU process checks at block boundaries."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from circuit_models import CircuitModel
from experiment_utils import log, write_json
from prepare_circuit_data import ROOT


def process_check(gpu_uuid):
    output = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"],
        text=True,
    )
    pids = []
    for line in output.splitlines():
        uuid, pid = [value.strip() for value in line.split(",")]
        if uuid == gpu_uuid and int(pid) != os.getpid():
            pids.append(int(pid))
    return {"utc": datetime.now(timezone.utc).isoformat(), "external_pids": pids}


def benchmark(model, task, rows, gpu_uuid):
    folder = ROOT / "report/core" / f"{model.name}_{task}"
    follow = folder / "followups"
    recipe = json.loads((folder / "scaling_recipe.json").read_text())
    paper = json.loads((follow / "paper_default.json").read_text())
    selected_expected = json.loads((follow / "latency_export.json").read_text())
    layout = model.layouts[0]
    test = [row for row in rows if row["split"] == "test"]
    examples = [model.encode(row["text"], task, layout) for row in test[:8]]
    paper_selection = paper["recipe"]["selection"]

    @contextmanager
    def condition_context(condition):
        if condition == "paper_default":
            heads = {
                key: value for key, value in paper_selection.items() if key != "neurons"
            }
            with model.scale(heads, paper["recipe"]["head_alpha"]):
                with model.scale(
                    {"neurons": paper_selection["neurons"]},
                    paper["recipe"]["neuron_alpha"],
                ):
                    yield
        elif condition == "scaled":
            with model.scale(recipe["selection"], recipe["alpha"]):
                yield
        else:
            yield

    latency = {condition: [] for condition in ["baseline", "scaled", "paper_default"]}
    checks = []
    for repeat in range(3):
        order = list(latency)
        if repeat % 2:
            order.reverse()
        for condition in order:
            before = process_check(gpu_uuid)
            before.update(repeat=repeat, condition=condition, boundary="before")
            checks.append(before)
            with condition_context(condition):
                first = model.forward(examples[0], layout)[0]
                if condition == "scaled":
                    assert first["margin"] == selected_expected["expected_margin"]
                elif condition == "paper_default":
                    expected = paper["test"][0]["predictions"][test[0]["id"]]["clean"]
                    assert first["margin"] == expected["margin"]
                for ids in examples:
                    model.forward(ids, layout)
                durations = []
                for index in range(40):
                    torch.cuda.synchronize()
                    began = time.perf_counter()
                    model.forward(examples[index % len(examples)], layout)
                    torch.cuda.synchronize()
                    durations.append((time.perf_counter() - began) * 1000)
            after = process_check(gpu_uuid)
            after.update(repeat=repeat, condition=condition, boundary="after")
            checks.append(after)
            latency[condition].append(
                {
                    "median_ms": float(np.median(durations)),
                    "p95_ms": float(np.quantile(durations, 0.95)),
                    "n": len(durations),
                }
            )
    write_json(
        follow / "latency_recheck.json",
        {
            "gpu_uuid": gpu_uuid,
            "layout": layout,
            "latency": latency,
            "environment_checks": checks,
            "no_external_process_observed": all(
                not item["external_pids"] for item in checks
            ),
            "margin_parity_verified": True,
            "note": "External GPU processes checked before and after each timing block; GPU clocks and host scheduling can still vary.",
        },
    )
    log(f"{model.name} {task} timing recheck complete")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--physical-gpu", type=int, required=True)
    args = parser.parse_args()
    gpu_uuid = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(args.physical_gpu),
            "--query-gpu=uuid",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    actual_uuid = str(torch.cuda.get_device_properties(0).uuid)
    if actual_uuid.replace("GPU-", "") != gpu_uuid.replace("GPU-", ""):
        raise RuntimeError("CUDA device and the requested physical GPU do not match")
    torch.set_num_threads(4)
    tasks = json.loads((ROOT / "data/circuit_tasks.json").read_text())["tasks"]
    for name in ["llama", "standard", "jeff"]:
        model = CircuitModel(name)
        for task in ["T1", "T4"]:
            benchmark(model, task, tasks[task], gpu_uuid)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
