# Adapted from RINC-CL/FLEX. Copyright (c) 2026 RINC-CL Contributors (MIT).
"""Task-specific LoRA experts with external prototype routing."""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.pytorch_utils import Conv1D

from ...utils import PeftType, transpose
from ..standard.lora import Linear, LoraConfig, LoraLayer, LoraModel


@dataclass
class PureLoRAConfig(LoraConfig):
    """The total rank budget is split equally across task slots."""

    expert_num: int = 8
    cur_task: int = 0

    def __post_init__(self):
        self.peft_type = PeftType.PURELORA


class PureLoRAModel(LoraModel):
    def _create_new_module(self, lora_config, adapter_name, target):
        is_conv = isinstance(target, Conv1D)
        if is_conv:
            in_features, out_features = getattr(target.weight, "ds_shape", target.weight.shape)
        elif isinstance(target, nn.Linear):
            in_features, out_features = target.in_features, target.out_features
        else:
            raise ValueError(f"Target module {target} not supported by PureLoRA.")
        # A Linear subclass may own packed weights and a custom matmul (e.g. bitsandbytes).
        if not is_conv and type(target) is not nn.Linear:
            return _WrappedPureLoRALinear(adapter_name, target, lora_config, self.model.training)
        return PureLoRALinear(
            adapter_name,
            in_features,
            out_features,
            bias=target.bias is not None,
            r=lora_config.r,
            lora_alpha=lora_config.lora_alpha,
            lora_dropout=lora_config.lora_dropout,
            init_lora_weights=lora_config.init_lora_weights,
            fan_in_fan_out=is_conv,
            is_target_conv_1d_layer=is_conv,
            expert_num=lora_config.expert_num,
            cur_task=lora_config.cur_task,
            train_signal=self.model.training,
        )

    def _replace_module(self, parent_module, child_name, new_module, old_module):
        if isinstance(new_module, _WrappedPureLoRALinear):
            # Do not register the same packed weight again on the wrapper.
            setattr(parent_module, child_name, new_module)
        else:
            super()._replace_module(parent_module, child_name, new_module, old_module)


class PureLoRAExpert(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.mlp = nn.Linear(in_features, out_features, bias=False)

    def forward(self, x):
        return self.mlp(x.to(self.mlp.weight.dtype)).to(x.dtype)


class _ExpertBank(nn.Module):
    def __init__(self, r, expert_num, cur_task):
        super().__init__()
        self.expert_num = expert_num
        self.cur_task = cur_task
        self.r = r // expert_num
        # Reuse the two packed projections across decoding steps, never across
        # training updates or checkpoint loads.
        self.register_buffer("_packed", None, persistent=False)
        self.register_load_state_dict_post_hook(self._clear_cache)

    def _clear_cache(self, module, incompatible_keys):
        self._packed = None

    def train(self, mode=True):
        if mode:
            self._packed = None
        return super().train(mode)

    def _concat(self, experts, dim):
        if torch.is_grad_enabled():
            return torch.cat([expert.mlp.weight for expert in experts], dim=dim)
        if self._packed is None:
            self._packed = torch.cat([expert.mlp.weight for expert in experts], dim=dim)
        return self._packed


class PureLoRALinearA(_ExpertBank):
    def __init__(self, in_features, r, expert_num, cur_task):
        super().__init__(r, expert_num, cur_task)
        self.loraA = nn.ModuleList(PureLoRAExpert(in_features, self.r) for _ in range(expert_num))

    def forward(self, x, task_id=None):
        return self.loraA[self.cur_task if task_id is None else task_id](x)

    def weighted_forward(self, x, lora_b, weights):
        if self.training:
            return lora_b(self(x))

        a = self._concat(self.loraA, dim=0)
        b = lora_b._concat(lora_b.loraB, dim=1)
        z = F.linear(x.to(a.dtype), a)
        # Each example keeps its own router across tokens and generation beams.
        if weights.ndim == 2:
            batch = weights.size(0)
            if z.ndim < 2 or z.size(0) % batch:
                raise ValueError(f"Cannot align {batch} PureLoRA routes with input shape {tuple(x.shape)}")
            if batch != z.size(0):
                weights = weights.repeat_interleave(z.size(0) // batch, dim=0)
            weights = weights.view(z.size(0), *([1] * (z.ndim - 2)), self.expert_num)
        rank_weights = weights.to(z).repeat_interleave(self.r, dim=-1)
        return F.linear(z * rank_weights, b).to(x.dtype)


class PureLoRALinearB(_ExpertBank):
    def __init__(self, r, out_features, expert_num, cur_task):
        super().__init__(r, expert_num, cur_task)
        self.loraB = nn.ModuleList(PureLoRAExpert(self.r, out_features) for _ in range(expert_num))

    def forward(self, x, task_id=None):
        return self.loraB[self.cur_task if task_id is None else task_id](x)


class PureLoRALinear(Linear):
    def __init__(
        self,
        adapter_name,
        in_features,
        out_features,
        r=0,
        lora_alpha=1,
        lora_dropout=0.0,
        fan_in_fan_out=False,
        train_signal=False,
        *,
        expert_num=8,
        cur_task=0,
        **kwargs,
    ):
        self._init_slots(expert_num, cur_task)
        super().__init__(
            adapter_name, in_features, out_features, r, lora_alpha, lora_dropout, fan_in_fan_out, **kwargs
        )
        self._init_router(train_signal)

    def _init_slots(self, expert_num, cur_task):
        self.expert_num = int(expert_num)
        self.cur_task = int(cur_task)
        if not 0 <= self.cur_task < self.expert_num:
            raise ValueError(f"Invalid PureLoRA task {cur_task} for {expert_num} experts")

    def _init_router(self, train_signal):
        router = torch.zeros(self.expert_num, dtype=torch.float32, device=self.weight.device)
        router[self.cur_task] = 1.0
        self.register_buffer("router", router, persistent=False)
        self.train(train_signal)

    def _base_forward(self, x):
        return F.linear(x, transpose(self.weight, self.fan_in_fan_out), bias=self.bias)

    def update_layer(self, adapter_name, r, lora_alpha, lora_dropout, init_lora_weights):
        if r <= 0 or r % self.expert_num:
            raise ValueError(f"PureLoRA rank r={r} must be a positive multiple of expert_num={self.expert_num}")
        self.r[adapter_name] = r
        self.lora_alpha[adapter_name] = lora_alpha
        self.scaling[adapter_name] = lora_alpha / r
        self.lora_dropout[adapter_name] = nn.Dropout(lora_dropout) if lora_dropout else nn.Identity()
        self.lora_A[adapter_name] = PureLoRALinearA(self.in_features, r, self.expert_num, self.cur_task)
        self.lora_B[adapter_name] = PureLoRALinearB(r, self.out_features, self.expert_num, self.cur_task)
        if init_lora_weights:
            self.reset_lora_parameters(adapter_name)
        self.lora_A[adapter_name].to(self.weight.device)
        self.lora_B[adapter_name].to(self.weight.device)

    def reset_lora_parameters(self, adapter_name):
        for a, b in zip(self.lora_A[adapter_name].loraA, self.lora_B[adapter_name].loraB):
            nn.init.normal_(a.mlp.weight, std=0.01)
            nn.init.zeros_(b.mlp.weight)

    def merge(self):
        raise ValueError("Input-dependent PureLoRA experts cannot be merged into one static weight.")

    def forward(self, x, **kwargs):
        result = self._base_forward(x)
        adapter = self.active_adapter
        if self.disable_adapters or adapter not in self.lora_A:
            return result
        delta = self.lora_A[adapter].weighted_forward(
            self.lora_dropout[adapter](x), self.lora_B[adapter], self.router
        )
        return (result + delta * self.scaling[adapter]).to(x.dtype)


class _WrappedPureLoRALinear(PureLoRALinear):
    def __init__(self, adapter_name, target, config, train_signal):
        # Reuse the original kernel, quantization state and train/eval behavior.
        nn.Module.__init__(self)
        LoraLayer.__init__(self, target.in_features, target.out_features)
        self._init_slots(config.expert_num, config.cur_task)
        self.base_layer = target
        self.active_adapter = adapter_name
        self.update_layer(adapter_name, config.r, config.lora_alpha, config.lora_dropout, config.init_lora_weights)
        self._init_router(train_signal)

    @property
    def weight(self):
        return self.base_layer.weight

    @property
    def bias(self):
        return self.base_layer.bias

    def _base_forward(self, x):
        return self.base_layer(x)


def apply_purelora_expert_trainable_mask(model: nn.Module, cur_task: int, adapter_name: str = "default") -> None:
    for layer in model.modules():
        if not isinstance(layer, PureLoRALinear) or adapter_name not in layer.lora_A:
            continue
        a = layer.lora_A[adapter_name].loraA
        b = layer.lora_B[adapter_name].loraB
        for i, (expert_a, expert_b) in enumerate(zip(a, b)):
            expert_a.requires_grad_(i == cur_task)
            expert_b.requires_grad_(i == cur_task)


def set_purelora_routing_weights(model: nn.Module, weights: torch.Tensor) -> None:
    """Set a shared [experts] or per-example [batch, experts] mixture."""
    if weights.ndim not in (1, 2) or not weights.numel():
        raise ValueError("PureLoRA expects a non-empty [experts] or [batch, experts] tensor")
    weights = weights.detach().float()
    total = weights.sum(dim=-1, keepdim=True)
    valid = weights.isfinite().all(dim=-1, keepdim=True) & (total > 0)
    weights = weights / total.clamp_min(1e-8)
    routes = {}
    for layer in model.modules():
        if not isinstance(layer, PureLoRALinear):
            continue
        if weights.size(-1) != layer.expert_num:
            raise ValueError(f"Expected {layer.expert_num} PureLoRA weights, got {weights.size(-1)}")
        key = (layer.weight.device, layer.cur_task)
        if key not in routes:
            fallback = weights.new_zeros(layer.expert_num)
            fallback[layer.cur_task] = 1
            routes[key] = torch.where(valid, weights, fallback).to(layer.weight.device)
        layer.router = routes[key]
