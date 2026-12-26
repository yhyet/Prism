# Adapted from RINC-CL/FLEX. Copyright (c) 2026 RINC-CL Contributors (MIT).
"""PureLoRA: independent task experts with CLIP prototype routing."""

from PEFT.utils.peft_scope_defaults import EXCLUDE_FOR_LLM_ONLY_INJECTION
from utils.infer_paths import DEFAULT_ROUTING_VISION_TOWER_PATH, DEFAULT_TEXT_TOWER_PATH

TRAIN_FLAG_OVERRIDES = {
    "--freeze_mm_mlp_adapter": "True",
    "--learning_rate": "2e-4",
}
TRAIN_GRADIENT_ACCUMULATION_STEPS = 1
TRAIN_BATCH_SIZES = {
    "coin": {i: 12 if i < 3 else 8 for i in range(8)},
    "ucit": {i: 4 for i in range(6)},
}

INFER_DEFAULTS = {
    "batch_size": 1,
    "routing_vision_tower": DEFAULT_ROUTING_VISION_TOWER_PATH,
    "text_tower": DEFAULT_TEXT_TOWER_PATH,
}

METHOD_CONFIG = {
    "lora_dropout": 0.05,
    "peft_target_modules": "attn_and_ffn",
    "exclude_module_path_segments": [*EXCLUDE_FOR_LLM_ONLY_INJECTION, "routing_vision_tower"],
    "mixture_logit_scale": 28.0,
}

# Total rank across slots, not per-expert rank (34 x 8 on FLEX).
METHOD_CONFIG_BY_BENCHMARK = {
    "coin": {"lora_r": 64, "lora_alpha": 128},
    "ucit": {"lora_r": 96, "lora_alpha": 192},
    "trigap": {"lora_r": 80, "lora_alpha": 160},
    "flex": {"lora_r": 272, "lora_alpha": 544},
}
