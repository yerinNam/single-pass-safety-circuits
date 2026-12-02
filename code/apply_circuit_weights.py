"""Apply the exported replacement columns once, then use the normal model forward."""

import argparse
import shutil
from pathlib import Path
import torch
from circuit_models import CircuitModel, MODELS


def load_edited_model(bundle_path):
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=True)
    recipe = bundle["recipe"]
    names = [
        name
        for name, (repo, revision) in MODELS.items()
        if (repo, revision) == (recipe["model"], recipe["revision"])
    ]
    if len(names) != 1:
        raise ValueError("The bundle does not identify a supported pinned model")
    model = CircuitModel(names[0])
    for kind, by_layer in bundle["columns"].items():
        for layer, columns in by_layer.items():
            indices = bundle["coordinates"][kind][layer]
            module = (
                model.layers[layer].mlp.down_proj
                if kind == "neurons"
                else model.layers[layer].self_attn.o_proj
            )
            if columns.shape != (module.out_features, len(indices)):
                raise ValueError(f"Column shape mismatch at {kind}, layer {layer}")
            if (
                len(set(indices)) != len(indices)
                or min(indices) < 0
                or max(indices) >= module.in_features
            ):
                raise ValueError(f"Invalid column coordinates at {kind}, layer {layer}")
    with torch.no_grad():
        for kind, by_layer in bundle["columns"].items():
            for layer, columns in by_layer.items():
                indices = bundle["coordinates"][kind][layer]
                module = (
                    model.layers[layer].mlp.down_proj
                    if kind == "neurons"
                    else model.layers[layer].self_attn.o_proj
                )
                module.weight[:, indices] = columns.to(
                    model.device, module.weight.dtype
                )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory for the exported checkpoint")
    model = load_edited_model(args.bundle)
    model.owner.save_pretrained(args.output)
    model.tokenizer.save_pretrained(args.output)
    if model.name == "jeff":
        for name in [
            "head.safetensors",
            "head_config.json",
            "jeff_config.json",
            "serving_rule.json",
        ]:
            shutil.copyfile(model.folder / name, args.output / name)
    print(f"Saved the edited model to {args.output}")


if __name__ == "__main__":
    main()
