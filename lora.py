"""Minimal hand-written LoRA utilities for Qwen2-style causal LMs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class LoRAConfig:
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: tuple[str, ...] = (
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    )

    @property
    def scaling(self) -> float:
        return self.alpha / self.r

    def to_dict(self) -> dict:
        data = asdict(self)
        data["target_modules"] = list(self.target_modules)
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "LoRAConfig":
        data = dict(data)
        if "target_modules" in data:
            data["target_modules"] = tuple(data["target_modules"])
        return cls(**data)


class LoRALinear(nn.Module):
    """A frozen Linear layer plus trainable low-rank adaptation."""

    def __init__(self, base_layer: nn.Linear, config: LoRAConfig) -> None:
        super().__init__()
        if not isinstance(base_layer, nn.Linear):
            raise TypeError("LoRALinear can only wrap torch.nn.Linear")
        if config.r <= 0:
            raise ValueError("LoRA rank r must be positive")

        self.base_layer = base_layer
        self.r = config.r
        self.alpha = config.alpha
        self.scaling = config.scaling
        self.dropout = nn.Dropout(config.dropout)

        for param in self.base_layer.parameters():
            param.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        device = base_layer.weight.device

        self.lora_A = nn.Parameter(torch.empty((self.r, in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((out_features, self.r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        dropped = self.dropout(x).to(self.lora_A.dtype)
        update = F.linear(dropped, self.lora_A)
        update = F.linear(update, self.lora_B) * self.scaling
        return result + update.to(result.dtype)


def freeze_model(model: nn.Module) -> None:
    for param in model.parameters():
        param.requires_grad = False


def _get_parent(model: nn.Module, module_name: str) -> tuple[nn.Module, str]:
    parts = module_name.split(".")
    parent = model
    for part in parts[:-1]:
        parent = getattr(parent, part)
    return parent, parts[-1]


def inject_lora(model: nn.Module, config: LoRAConfig) -> list[str]:
    """Replace target Linear modules with LoRALinear wrappers."""

    freeze_model(model)
    replaced: list[str] = []
    target_modules = set(config.target_modules)

    for name, module in list(model.named_modules()):
        if isinstance(module, LoRALinear):
            continue
        leaf_name = name.rsplit(".", 1)[-1]
        if leaf_name in target_modules and isinstance(module, nn.Linear):
            parent, child_name = _get_parent(model, name)
            setattr(parent, child_name, LoRALinear(module, config))
            replaced.append(name)

    if not replaced:
        raise ValueError(f"No target Linear modules found for {sorted(target_modules)}")
    return replaced


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if "lora_A" in name or "lora_B" in name
    }


def save_lora_adapter(model: nn.Module, path: str, config: LoRAConfig, metadata: dict | None = None) -> None:
    payload = {
        "config": config.to_dict(),
        "state_dict": lora_state_dict(model),
        "metadata": metadata or {},
    }
    torch.save(payload, path)


def load_lora_adapter(model: nn.Module, path: str, map_location: str | torch.device = "cpu") -> dict:
    payload = torch.load(path, map_location=map_location)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    unexpected_lora = [name for name in unexpected if "lora_" in name]
    missing_lora = [name for name in missing if "lora_" in name]
    if unexpected_lora or missing_lora:
        raise RuntimeError(f"LoRA load mismatch: missing={missing_lora}, unexpected={unexpected_lora}")
    return payload


def trainable_parameter_summary(model: nn.Module) -> dict[str, int | float]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    ratio = trainable / total if total else 0.0
    return {"trainable": trainable, "total": total, "ratio": ratio}


def iter_lora_modules(model: nn.Module) -> Iterable[tuple[str, LoRALinear]]:
    for name, module in model.named_modules():
        if isinstance(module, LoRALinear):
            yield name, module
