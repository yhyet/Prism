# Adapted from RINC-CL/FLEX. Copyright (c) 2026 RINC-CL Contributors (MIT).
"""PureLoRA: train one expert per task; route by frozen CLIP prototypes."""

from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from config.backbone.constants import IMAGE_TOKEN_INDEX
from config.backbone.registry import get_routing_feature_dim
from method.base.integration import CLIntegration
from method.base.peft_extension import register_peft_extension
from method.base.routing_utils import (
    extract_routing_image_features,
    resolve_clip_tokenizer,
    resolve_text_tower,
)
from method.factory import CLMethodFactory
from PEFT import get_peft_model
from PEFT.tuners.custom.purelora import (
    PureLoRAConfig,
    PureLoRAModel,
    apply_purelora_expert_trainable_mask,
    set_purelora_routing_weights,
)


def ensure_peft_extension_registered():
    register_peft_extension("PURELORA", PureLoRAConfig, PureLoRAModel)


@CLMethodFactory.register("purelora")
class PureloraIntegration(CLIntegration):
    """The current slot is fixed for training and never inferred from the test task."""

    STATE_FILE = "purelora_state.pt"
    MODALITIES = ("image", "text")

    def __init__(self, config):
        super().__init__(config)
        self.task_num = int(config.task_num)
        self.cur_task = int(config.cur_task)
        self.feature_dim = get_routing_feature_dim(getattr(config, "backbone", None))
        self.scale = float(config.mixture_logit_scale)
        if not 0 <= self.cur_task < self.task_num:
            raise ValueError(f"Invalid task {self.cur_task} for {self.task_num} PureLoRA experts")
        if config.lora_r <= 0 or config.lora_r % self.task_num:
            raise ValueError("PureLoRA total rank must be a positive multiple of task_num")

        # Match FLEX's initial one-sample prior. Keep counts and means in FP32
        # outside the backbone so bf16 training cannot round away count increments.
        self.anchors = 0.1 * torch.randn(2, self.task_num, self.feature_dim)
        self.counts = torch.ones(2, self.task_num)

    def initialize_model(self, model):
        ensure_peft_extension_registered()
        model.requires_grad_(False)
        adapter = PureLoRAConfig(
            target_modules=collect_peft_target_linear_suffixes(model, self.config),
            exclude_module_path_segments=self.peft_exclude_module_path_segments,
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            expert_num=self.task_num,
            cur_task=self.cur_task,
            task_type="CAUSAL_LM",
            bias="none",
        )
        peft_model = get_peft_model(model._base_model, adapter)
        # CLModel stores both a direct reference and the registered submodule.
        model._base_model = peft_model
        model._modules["_base_model"] = peft_model
        apply_purelora_expert_trainable_mask(peft_model, self.cur_task)

    @staticmethod
    def _text_features(model, input_ids):
        clip = resolve_clip_tokenizer(model)
        tower = resolve_text_tower(model)
        if input_ids is None or clip is None or tower is None:
            return None
        tokenizer = model.tokenizer
        ids = input_ids.masked_fill(input_ids == IMAGE_TOKEN_INDEX, tokenizer.pad_token_id or 0)
        decoded = tokenizer.batch_decode(ids.cpu(), skip_special_tokens=True)
        # Vicuna puts text-only questions on the same line as the system prompt.
        prompts = [s.partition(" ASSISTANT:")[0].split("USER:", 1)[-1].strip() for s in decoded]
        tokens = clip(prompts, padding="longest", max_length=77, truncation=True, return_tensors="pt")
        features = tower(tokens.to(input_ids.device))
        return features[0] if isinstance(features, tuple) else features

    def _update_prototypes(self, features):
        # Reduce sums and sample counts, not per-rank means. Only rank 0 saves.
        stats = self.anchors.new_zeros(2, self.feature_dim + 1)
        for i, values in enumerate(features):
            if values is not None:
                stats[i, :-1] = values.sum(dim=0)
                stats[i, -1] = values.size(0)
        if dist.is_initialized():
            dist.all_reduce(stats)
        means = self.anchors[:, self.cur_task]
        counts = self.counts[:, self.cur_task, None]
        means.mul_(counts).add_(stats[:, :-1])
        counts.add_(stats[:, -1:])
        means.div_(counts)

    def _mixture(self, features):
        scores = 0
        available = self.counts > 1
        for i, values in enumerate(features):
            if values is None:
                available[i] = False
                continue
            similarity = F.normalize(values) @ F.normalize(self.anchors[i]).T
            scores = scores + similarity * available[i]
        # Average modalities per expert; do not allocate mass to unseen slots.
        n = available.sum(dim=0)
        if not n.any():
            raise RuntimeError("No trained PureLoRA prototypes for the available modalities")
        logits = self.scale * scores / n.clamp_min(1)
        return logits.masked_fill(n == 0, -torch.inf).softmax(dim=-1)

    @torch.no_grad()
    def on_input_prep(self, model, args, kwargs, context):
        images = kwargs.get("images")
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        if model._base_model.training and images is not None and input_ids is not None:
            # The collator pads text-only rows with a dummy image for LLaVA.
            has_image = input_ids.eq(IMAGE_TOKEN_INDEX).any(dim=1)
            if not has_image.any():
                images = None
            elif not has_image.all():
                images = images[has_image] if torch.is_tensor(images) else [
                    img for img, keep in zip(images, has_image.tolist()) if keep
                ]
        image = extract_routing_image_features(model, images) if images is not None else None
        text = self._text_features(model, input_ids)
        if image is None and text is None:
            raise RuntimeError("PureLoRA requires image or text routing features")
        device = image.device if image is not None else text.device
        self.anchors = self.anchors.to(device)
        self.counts = self.counts.to(device)
        features = [
            None if v is None else torch.atleast_2d(v).to(device, torch.float32)
            for v in (image, text)
        ]
        # Use the PEFT model's mode: CLModel delegates train/eval to it.
        if model._base_model.training:
            self._update_prototypes(features)
        else:
            set_purelora_routing_weights(model._base_model, self._mixture(features))

    def pre_generate_hook(self, model, input_ids, images, context):
        # generate() bypasses CLModel.forward; compute one route per prompt.
        if model._base_model.training:
            return False
        self.on_input_prep(model, (input_ids,), {"images": images}, context)
        return True

    def save_extra_state(self, output_dir, model=None):
        state = {
            "method": "purelora",
            "task_num": self.task_num,
            "cur_task": self.cur_task,
            "feature_dim": self.feature_dim,
            "mixture_logit_scale": self.scale,
        }
        # Keep the list-of-tensors layout of the released FLEX checkpoints.
        for i, name in enumerate(self.MODALITIES):
            state[f"{name}_anchors"] = list(self.anchors[i].cpu().split(1))
            state[f"{name}_boundary"] = list(self.counts[i].cpu().split(1))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        torch.save(state, Path(output_dir) / self.STATE_FILE)
        return True

    def resume_adapter(self, model, checkpoint):
        model._base_model.load_adapter(checkpoint, adapter_name="default", is_trainable=True)
        self.load_extra_state(checkpoint, model=model)

    def load_extra_state(self, load_dir, model=None):
        state = torch.load(Path(load_dir) / self.STATE_FILE, map_location="cpu", weights_only=True)
        if state["task_num"] != self.task_num or state["feature_dim"] != self.feature_dim:
            raise ValueError("PureLoRA checkpoint does not match task count or routing feature size")
        for i, name in enumerate(self.MODALITIES):
            self.anchors[i].copy_(torch.cat(state[f"{name}_anchors"]))
            self.counts[i].copy_(torch.cat(state[f"{name}_boundary"]))
        return True

    def get_inference_config(self):
        return {"task_num": self.task_num, "mixture_logit_scale": self.scale}

    def on_forward_start(self, model, context):
        pass

    def on_forward_end(self, model, outputs, context):
        return outputs

    def on_task_end(self, model, context, task_id):
        pass
