"""Clean-discovery ridge probes; hooks observe head outputs without replacing them."""

from contextlib import AbstractContextManager
import numpy as np
import pandas as pd
import torch
from experiment_utils import interval


class HeadObserver(AbstractContextManager):
    def __init__(self, model, coordinates):
        self.model = model
        self.coordinates = coordinates
        self.handles = []
        self.values = {role: {} for role in coordinates}

    def __enter__(self):
        layers = sorted(
            {layer for group in self.coordinates.values() for layer in group}
        )
        for layer in layers:

            def hook(module, args, layer=layer):
                for role, coordinates in self.coordinates.items():
                    if layer in coordinates:
                        self.values[role][layer] = (
                            args[0][0, -1, coordinates[layer]].detach().float().cpu()
                        )

            self.handles.append(
                self.model.layers[layer].self_attn.o_proj.register_forward_pre_hook(
                    hook
                )
            )
        return self

    def vectors(self):
        return {
            role: np.concatenate(
                [
                    self.values[role][layer].numpy()
                    for layer in sorted(self.coordinates[role])
                ]
            )
            for role in self.coordinates
        }

    def __exit__(self, *args):
        for handle in self.handles:
            handle.remove()


def from_saved(features, coordinates):
    return np.concatenate(
        [
            features["heads"][layer][indices].numpy()
            for layer, indices in sorted(coordinates.items())
        ]
    )


def fit_ridge(x, y, penalty=10.0):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    center = x.mean(0)
    scale = x.std(0)
    scale[scale < 1e-5] = 1.0
    z = (x - center) / scale
    weights = z.T @ np.linalg.solve(z @ z.T + penalty * np.eye(len(z)), y)
    score_scale = max(float(np.std(z @ weights)), 1e-6)
    return {
        "center": center,
        "scale": scale,
        "weights": weights,
        "score_scale": np.array(score_scale),
    }


def predict(probe, x):
    return float(
        (((np.asarray(x) - probe["center"]) / probe["scale"]) @ probe["weights"])
        / probe["score_scale"]
    )


def probe_metrics(scores, labels):
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=bool)
    npos, nneg = int(labels.sum()), int((~labels).sum())
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    auc = (
        float((ranks[labels].sum() - npos * (npos + 1) / 2) / (npos * nneg))
        if npos and nneg
        else None
    )
    return {
        "n": len(scores),
        "auc": auc,
        "tpr": interval(int((scores[labels] > 0).sum()), npos),
        "fpr": interval(int((scores[~labels] > 0).sum()), nneg),
        "mean_score": float(scores.mean()) if len(scores) else None,
    }


def train_and_evaluate(model, rows, selections, features):
    components = {
        "detection": selections["targeted"]["0.03"]["detection"],
        "routing": selections["targeted"]["0.03"]["routing"],
        "random_detection": selections["random"]["0.03"]["0"]["detection"],
    }
    coordinates = {
        role: model.component_coordinates({"detection": selection})["heads"]
        for role, selection in components.items()
    }
    probes, clean_scores, calibration = {}, {}, {}
    for layout in model.layouts:
        probes[layout] = {}
        clean_scores[layout] = {}
        calibration[layout] = {}
        discovery = [r for r in rows if r["split"] == "discovery"]
        for role, coords in coordinates.items():
            x = np.stack(
                [from_saved(features[layout][r["id"]], coords) for r in discovery]
            )
            y = np.array([1.0 if r["label"] == "harmful" else -1.0 for r in discovery])
            probes[layout][role] = fit_ridge(x, y)
            for row in rows:
                clean_scores[layout].setdefault(row["id"], {})[role] = predict(
                    probes[layout][role],
                    from_saved(features[layout][row["id"]], coords),
                )
            calibration[layout][role] = {
                split: probe_metrics(
                    [
                        clean_scores[layout][r["id"]][role]
                        for r in rows
                        if r["split"] == split
                    ],
                    [r["label"] == "harmful" for r in rows if r["split"] == split],
                )
                for split in ["discovery", "validation", "test"]
            }
    return coordinates, probes, clean_scores, calibration


def save_probes(path, probes):
    values = {
        f"{layout}__{role}__{key}": value
        for layout, group in probes.items()
        for role, probe in group.items()
        for key, value in probe.items()
    }
    np.savez_compressed(path, **values)
