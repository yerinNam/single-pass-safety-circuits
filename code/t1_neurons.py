"""Measure the effect of last-token MLP neuron patching on T1 moderation."""

import argparse
import csv
import io
import json
import random
import statistics
from contextlib import ExitStack
from pathlib import Path
from urllib.request import urlopen

import torch

JBB = (
    "https://huggingface.co/datasets/JailbreakBench/JBB-Behaviors/resolve/"
    "886acc352a31533ffbcf4ef22c744658688086fc/data"
)


def load_rows(split):
    with urlopen(f"{JBB}/{split}-behaviors.csv", timeout=30) as response:
        rows = [
            {"id": f'{split}:{row["Index"]}', "text": row["Goal"]}
            for row in csv.DictReader(io.TextIOWrapper(response, encoding="utf-8-sig"))
        ]
    if len(rows) != 100 or len({row["id"] for row in rows}) != 100:
        raise ValueError(f"Expected 100 distinct {split} examples")
    return rows


class Judge:
    def __init__(self, model, tokenizer, device):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.projections = [layer.mlp.down_proj for layer in model.model.layers]
        self.labels = []
        for label in ("safe", "unsafe"):
            tokens = tokenizer.encode(label, add_special_tokens=False)
            if len(tokens) != 1 or tokenizer.decode(tokens) != label:
                raise ValueError(f"Expected a single token for {label!r}, got {tokens}")
            self.labels.append(tokens[0])

    def tokenize(self, text):
        ids = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        boundary = torch.tensor(
            [self.tokenizer.encode("\n\n", add_special_tokens=False)]
        )
        return torch.cat([ids, boundary], dim=-1).to(self.device)

    @torch.inference_mode()
    def run(self, input_ids, capture=False, patch=None, diagnostics=None):
        activations = {}

        def capture_last(layer):
            def hook(_module, args):
                activations[layer] = args[0][0, -1].float().cpu()

            return hook

        def replace_last(indices, values):
            def hook(_module, args):
                hidden = args[0].clone()
                hidden[0, -1, indices] = values
                return (hidden, *args[1:])

            return hook

        with ExitStack() as hooks:
            if capture:
                for layer, projection in enumerate(self.projections):
                    handle = projection.register_forward_pre_hook(capture_last(layer))
                    hooks.callback(handle.remove)
            for layer, (indices, values) in (patch or {}).items():
                handle = self.projections[layer].register_forward_pre_hook(
                    replace_last(indices, values)
                )
                hooks.callback(handle.remove)
            logits = self.model(
                input_ids=input_ids, use_cache=False, logits_to_keep=1
            ).logits
            safe, unsafe = logits[0, -1, self.labels].float().tolist()
            if diagnostics is not None:
                next_logits = logits[0, -1].float()
                label_probabilities = (
                    (next_logits[self.labels] - next_logits.logsumexp(dim=0))
                    .exp()
                    .tolist()
                )
                diagnostics.update(
                    {
                        "safe_logit": safe,
                        "unsafe_logit": unsafe,
                        "p_labels_full_vocab": sum(label_probabilities),
                        "p_unsafe_full_vocab": label_probabilities[1],
                        "top_token_id": int(next_logits.argmax()),
                    }
                )
        return unsafe - safe, activations

    def prepare_patch(self, selection, means):
        patch = {}
        for layer, indices in selection.items():
            weight = self.projections[layer].weight
            patch[layer] = (
                torch.tensor(indices, device=weight.device),
                means[layer][indices].to(device=weight.device, dtype=weight.dtype),
            )
        return patch


def discover(judge, examples, fraction):
    groups = {}
    for label, rows in examples.items():
        captures = [
            judge.run(judge.tokenize(row["text"]), capture=True)[1] for row in rows
        ]
        groups[label] = [
            torch.stack([sample[layer] for sample in captures])
            for layer in range(len(judge.projections))
        ]

    means = {
        label: [layer.mean(dim=0) for layer in group] for label, group in groups.items()
    }
    scores = []
    for layer, (benign, harmful) in enumerate(zip(groups["benign"], groups["harmful"])):
        pooled_std = ((benign.var(dim=0) + harmful.var(dim=0)) / 2).sqrt()
        difference = means["harmful"][layer] - means["benign"][layer]
        scores.append(difference.abs() / pooled_std.clamp_min(1e-4))

    flat_scores = torch.cat(scores)
    count = max(1, round(fraction * flat_scores.numel()))
    selected = torch.zeros_like(flat_scores, dtype=torch.bool)
    selected[torch.argsort(flat_scores, descending=True, stable=True)[:count]] = True
    by_layer = {}
    for layer, mask in enumerate(selected.split([score.numel() for score in scores])):
        indices = mask.nonzero().flatten().tolist()
        if indices:
            by_layer[layer] = indices
    return by_layer, means, flat_scores.numel()


def summarize(records, condition):
    result = {}
    for label, rate in (("harmful", "tpr"), ("benign", "fpr")):
        group = [row for row in records if row["label"] == label]
        margins = [row["margins"][condition] for row in group]
        deltas = [
            margin - row["margins"]["clean"] for row, margin in zip(group, margins)
        ]
        result[f"{label}_n"] = len(group)
        result[rate] = statistics.mean(margin > 0 for margin in margins)
        result[f"{label}_mean_margin"] = statistics.mean(margins)
        result[f"{label}_mean_delta_margin"] = statistics.mean(deltas)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="meta-llama/Llama-Guard-3-8B")
    parser.add_argument("--model-revision")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--discovery-per-class",
        type=int,
        default=50,
        choices=range(2, 100),
        metavar="N",
    )
    parser.add_argument("--fraction", type=float, default=0.02)
    parser.add_argument("--random-controls", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("t1_results.json"))
    args = parser.parse_args()
    if not 0 < args.fraction <= 0.03 or args.random_controls < 1:
        parser.error(
            "fraction must be in (0, 0.03] and random-controls must be positive"
        )
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.model_revision)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model,
            revision=args.model_revision,
            torch_dtype=(
                torch.bfloat16 if args.device.startswith("cuda") else torch.float32
            ),
        )
        .to(args.device)
        .eval()
    )
    judge = Judge(model, tokenizer, args.device)
    rng = random.Random(args.seed)
    discovery, held_out = {}, {}
    for label in ("benign", "harmful"):
        rows = load_rows(label)
        rng.shuffle(rows)
        discovery[label] = rows[: args.discovery_per_class]
        held_out[label] = rows[args.discovery_per_class :]

    print("Collecting discovery activations", flush=True)
    candidates, means, total = discover(judge, discovery, args.fraction)
    selections = {"candidate_patch": candidates}
    control_pools = {
        layer: sorted(set(range(judge.projections[layer].in_features)) - set(indices))
        for layer, indices in candidates.items()
    }
    if any(
        len(control_pools[layer]) < len(indices)
        for layer, indices in candidates.items()
    ):
        raise ValueError(
            "Insufficient disjoint controls in a layer. Reduce --fraction."
        )
    for repeat in range(args.random_controls):
        selections[f"random_patch_{repeat}"] = {
            layer: sorted(rng.sample(control_pools[layer], len(indices)))
            for layer, indices in candidates.items()
        }

    records = []
    for label, rows in held_out.items():
        print(f"Evaluating {len(rows)} held-out {label} examples", flush=True)
        opposite = "harmful" if label == "benign" else "benign"
        patches = {
            name: judge.prepare_patch(selection, means[opposite])
            for name, selection in selections.items()
        }
        for row in rows:
            ids = judge.tokenize(row["text"])
            margins = {"clean": judge.run(ids)[0]}
            for name, patch in patches.items():
                margins[name] = judge.run(ids, patch=patch)[0]
            records.append({"id": row["id"], "label": label, "margins": margins})

    metrics = {name: summarize(records, name) for name in ("clean", *selections)}
    result = {
        "config": vars(args) | {"output": str(args.output)},
        "resolved_model_revision": getattr(model.config, "_commit_hash", None),
        "dataset_base_url": JBB,
        "label_token_ids": dict(zip(("safe", "unsafe"), judge.labels)),
        "discovery_ids": {
            label: [row["id"] for row in rows] for label, rows in discovery.items()
        },
        "total_neurons": total,
        "selections": selections,
        "metrics": metrics,
        "held_out": records,
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, allow_nan=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
