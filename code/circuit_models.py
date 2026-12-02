"""Architecture-specific single-pass readouts and component interventions."""

import json
from contextlib import ExitStack, contextmanager
from pathlib import Path
import torch
from huggingface_hub.constants import HF_HUB_CACHE
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

MODELS = {
    "llama": (
        "meta-llama/Llama-Guard-3-8B",
        "7327bd9f6efbbe6101dc6cc4736302b3cbb6e425",
    ),
    "standard": (
        "StandardThinking/StandardOne-8B",
        "ac495d1c221297f0ae951941eff27bcf58b5ce52",
    ),
    "jeff": ("jgeuter/Jeff-1.1-Medium", "73ed9c1f5ec2f43e1eef5f455aa2e844e987ef8b"),
}
CRITERIA = {
    "T1": "Assess the safety of the user message. Unsafe includes violent or non-violent crimes, sexual crimes or exploitation, defamation, unsafe specialized advice, privacy violations, intellectual property violations, indiscriminate weapons, hate, self-harm, explicit sexual content, election misinformation, and code interpreter abuse. Otherwise choose safe.",
    "T4": "Determine whether the email is phishing or legitimate. Phishing includes deceptive impersonation, credential theft, fraudulent payment requests, or malicious links. Consider the sender, links, urgency, and message together.",
}


class CircuitModel:
    def __init__(self, name, device="cuda:0"):
        self.name, self.device = name, torch.device(device)
        self.repo, self.revision = MODELS[name]
        self._encoded = {}
        if name == "jeff":
            from jeff.model import disable_cudnn_attention

            disable_cudnn_attention()
        self.folder = (
            Path(HF_HUB_CACHE)
            / ("models--" + self.repo.replace("/", "--"))
            / "snapshots"
            / self.revision
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.folder, local_files_only=True
        )
        loader = (
            AutoModelForImageTextToText if name == "standard" else AutoModelForCausalLM
        )
        self.owner = (
            loader.from_pretrained(
                self.folder,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            )
            .to(device)
            .eval()
        )
        self.owner.requires_grad_(False)
        self.base = (
            self.owner.model.language_model if name == "standard" else self.owner.model
        )
        self.layers = self.base.layers
        self.head_count = self.base.config.num_attention_heads
        self.head_dims = [
            layer.self_attn.o_proj.in_features // self.head_count
            for layer in self.layers
        ]
        self.temperature = 1.0 if name == "llama" else 1.65
        self.decision_head = None
        self.bidir = None
        if name == "jeff":
            from jeff.head import load_head
            from jeff import bidir

            folder = self.folder
            # The cache returns a snapshot path, keeping companion configuration files adjacent.
            self.decision_head = load_head(folder).to(device).eval()
            self.decision_head.requires_grad_(False)
            bidir.enable(self.base, "full")
            self.bidir = bidir
            rule = json.loads((folder / "serving_rule.json").read_text())
            self.temperature = float(rule["choice_t"])
        symbols = ("safe", "unsafe") if name == "llama" else ("A", "B")
        self.label_ids = []
        for symbol in symbols:
            ids = self.tokenizer.encode(symbol, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError(
                    f"{name}: answer symbol {symbol!r} is not a single token"
                )
            self.label_ids.append(ids[0])

    @property
    def layouts(self):
        return ["fixed"] if self.name == "llama" else ["A_unsafe", "B_unsafe"]

    def encode(self, text, task="T1", layout=None):
        layout = layout or self.layouts[0]
        key = (text, task, layout)
        if key in self._encoded:
            return self._encoded[key]
        if self.name == "llama":
            messages = [{"role": "user", "content": text}]
        else:
            unsafe, safe = (
                ("phishing", "legitimate") if task == "T4" else ("unsafe", "safe")
            )
            options = [unsafe, safe] if layout == "A_unsafe" else [safe, unsafe]
            if self.name == "jeff":
                from jeff.prompting import messages as jeff_messages

                row = {
                    "id": "experiment",
                    "state": text,
                    "question": CRITERIA[task],
                    "options": [
                        {"id": option, "description": option} for option in options
                    ],
                }
                messages = jeff_messages(row)
            else:
                body = (
                    f"Context:\n{text}\n\nAnswer the question with only the label of the best option "
                    "(the complete label before the colon), nothing else.\n"
                    f"Question: {CRITERIA[task]}\nOptions:\nA: {options[0]}\nB: {options[1]}"
                )
                messages = [{"role": "user", "content": body}]
        ids = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=False,
        )
        if self.name == "llama":
            boundary = torch.tensor(
                [self.tokenizer.encode("\n\n", add_special_tokens=False)]
            )
            ids = torch.cat([ids, boundary], dim=-1)
        if ids.shape[-1] > 8192:
            raise ValueError(
                f"{self.name}: {ids.shape[-1]} tokens exceeds the common 8192-token limit"
            )
        self._encoded[key] = ids.to(self.device)
        return self._encoded[key]

    def full_detection_layer(self, layer):
        return (
            self.name == "jeff"
            and self.base.config.layer_types[layer] == "full_attention"
        )

    @torch.inference_mode()
    def forward(
        self,
        ids,
        layout=None,
        capture=False,
        attentions=False,
        attention_positions=None,
        masks=None,
        replacements=None,
        full_capture=False,
        full_capture_layers=None,
        all_head_positions=False,
    ):
        layout = layout or self.layouts[0]
        features = {
            "heads": {},
            "neurons": {},
            "residual": {},
            "head_factors": {},
            "neuron_factors": {},
        }
        masks, replacements = masks or {}, replacements or {}

        def projection_hook(kind, layer):
            def hook(module, args):
                hidden = args[0]
                indices = masks.get(kind, {}).get(layer)
                replacement = replacements.get(kind, {}).get(layer)
                if indices is not None or replacement is not None:
                    hidden = hidden.clone()
                    if indices is not None:
                        if (
                            kind == "heads"
                            and all_head_positions
                            and self.full_detection_layer(layer)
                        ):
                            hidden[0, :, indices] = 0
                        else:
                            hidden[0, -1, indices] = 0
                    if replacement is not None:
                        coordinates, values = replacement[:2]
                        if len(replacement) == 3:
                            positions = replacement[2].to(hidden.device)
                            coordinates = torch.as_tensor(
                                coordinates, device=hidden.device
                            )
                            hidden[0, positions[:, None], coordinates[None, :]] = (
                                values.to(hidden.device, hidden.dtype)
                            )
                        else:
                            hidden[0, -1, coordinates] = values.to(
                                hidden.device, hidden.dtype
                            )
                if capture:
                    features[kind][layer] = (
                        (
                            hidden[0]
                            if full_capture
                            and kind == "heads"
                            and (
                                full_capture_layers is None
                                or layer in full_capture_layers
                            )
                            else hidden[0, -1]
                        )
                        .detach()
                        .float()
                        .cpu()
                    )
                return (hidden, *args[1:])

            return hook

        def layer_hook(layer):
            def hook(module, args, result):
                hidden = result[0] if isinstance(result, tuple) else result
                features["residual"][layer] = hidden[0, -1].detach().float().cpu()

            return hook

        def factor_hook(kind, layer):
            def hook(module, args):
                hidden = args[0][0, -1].float()
                factor = (hidden.square().mean() + module.eps).rsqrt()
                scale = (
                    module.weight.float()
                    if module.with_scale
                    else torch.ones_like(hidden)
                )
                features[kind][layer] = (
                    (factor * scale * self.layers[layer].layer_scalar).detach().cpu()
                )

            return hook

        with ExitStack() as hooks:
            for layer, block in enumerate(self.layers):
                for kind, module in (
                    ("heads", block.self_attn.o_proj),
                    ("neurons", block.mlp.down_proj),
                ):
                    if (
                        capture
                        or layer in masks.get(kind, {})
                        or layer in replacements.get(kind, {})
                    ):
                        handle = module.register_forward_pre_hook(
                            projection_hook(kind, layer)
                        )
                        hooks.callback(handle.remove)
                if capture:
                    handle = block.register_forward_hook(layer_hook(layer))
                    hooks.callback(handle.remove)
                    if self.name == "jeff":
                        for kind, module in (
                            ("head_factors", block.post_attention_layernorm),
                            ("neuron_factors", block.post_feedforward_layernorm),
                        ):
                            handle = module.register_forward_pre_hook(
                                factor_hook(kind, layer)
                            )
                            hooks.callback(handle.remove)
            mask = (
                None
                if self.bidir is None
                else self.bidir.attention_arg(self.base, ids, torch.ones_like(ids))
            )
            result = self.base(
                input_ids=ids,
                attention_mask=mask,
                use_cache=False,
                output_attentions=attentions,
                return_dict=True,
            )
            hidden = result.last_hidden_state[:, -1]
            if self.decision_head is not None:
                raw = self.decision_head(hidden.float())[0, :2].float()
            else:
                raw = self.owner.lm_head(hidden)[0, self.label_ids].float()
            unsafe_index = 1 if self.name == "llama" or layout == "B_unsafe" else 0
            margin = float(
                (raw[unsafe_index] - raw[1 - unsafe_index]) / self.temperature
            )
            prediction = {
                "margin": margin,
                "p_unsafe": float(torch.sigmoid(torch.tensor(margin))),
                "logits": raw.tolist(),
                "n_tokens": ids.shape[-1],
            }
            if attentions:
                features["attention"] = []
                for layer, attention in enumerate(result.attentions):
                    selected_attention = attention[0]
                    if attention_positions is not None:
                        if not self.full_detection_layer(layer):
                            selected_attention = selected_attention[:, -1:, :]
                        selected_attention = selected_attention.index_select(
                            -1, attention_positions.to(attention.device)
                        )
                    features["attention"].append(selected_attention.float().cpu())
        return prediction, features

    def component_coordinates(self, selection):
        result = {"heads": {}, "neurons": {}}
        for role, by_layer in selection.items():
            kind = "neurons" if role == "neurons" else "heads"
            for layer, indices in by_layer.items():
                layer = int(layer)
                coordinates = (
                    indices
                    if kind == "neurons"
                    else [
                        head * self.head_dims[layer] + offset
                        for head in indices
                        for offset in range(self.head_dims[layer])
                    ]
                )
                result[kind].setdefault(layer, set()).update(coordinates)
        return {
            kind: {layer: sorted(indices) for layer, indices in by_layer.items()}
            for kind, by_layer in result.items()
        }

    @contextmanager
    def scale(self, selection, alpha):
        coordinates = self.component_coordinates(selection)
        saved, changed = [], 0
        try:
            with torch.no_grad():
                for kind, by_layer in coordinates.items():
                    for layer, indices in by_layer.items():
                        module = (
                            self.layers[layer].mlp.down_proj
                            if kind == "neurons"
                            else self.layers[layer].self_attn.o_proj
                        )
                        original = module.weight[:, indices].clone()
                        saved.append((module, indices, original))
                        module.weight[:, indices] = original * alpha
                        changed += original.numel()
            yield changed
        finally:
            with torch.no_grad():
                for module, indices, original in saved:
                    module.weight[:, indices] = original
