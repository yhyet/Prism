# Adapted from RINC-CL/FLEX. Copyright (c) 2026 RINC-CL Contributors (MIT).
"""FLEX v1.0.1: https://huggingface.co/datasets/yhyet/FLEX"""
import os
from pathlib import Path

from ..paths.common import CHECKPOINT_DIR


FLEX_ROOT = Path(os.getenv("FLEX_ROOT", "/path/to/datasets/FLEX")).expanduser()
FLEX_INSTRUCTION_ROOT = Path(os.getenv("FLEX_INSTRUCTION_ROOT", FLEX_ROOT / "instructions")).expanduser()

# Image paths in the release are relative to one of these four roots.
COIN = Path(os.getenv("PRISM_COIN_ROOT", "/path/to/datasets/CoIN")).expanduser()
UCIT = Path(os.getenv("PRISM_UCIT_ROOT", "/path/to/datasets/UCIT/UCIT")).expanduser()
TRIGAP = Path(os.getenv("PRISM_TRIGAP_IMAGE_ROOT", "/path/to/datasets/TriGap/images")).expanduser()
MLLM_CL = Path(os.getenv("PRISM_MLLM_CL_ROOT", "/path/to/datasets/MLLM-CL")).expanduser()

# Fixed release order: (instruction directory, image root, FLEX metric).
# None reuses Prism's existing evaluator for that task.
_TASKS = [
    *((f"ImageNet200_{i}", COIN, "imagenet") for i in range(1, 6)),
    ("ArxivQA", UCIT, None),
    ("Vizcap", COIN, "caption"),
    ("IconQA", UCIT, None),
    ("CLEVR", UCIT, None),
    ("Flickr30k", UCIT, "caption"),
    ("ScienceQA", COIN, None),
    ("TextVQA", COIN, None),
    ("GQA", COIN, "gqa"),
    ("VQAv2", COIN, None),
    ("OCRVQA", COIN, None),
    ("PMCVQA", TRIGAP, None),
    ("DocVQA_v2", TRIGAP, "anls"),
    ("ChartQA", TRIGAP, None),
    ("InfographicVQA", TRIGAP, None),
    ("Roadside", TRIGAP, None),
    ("ChemVQA", TRIGAP, None),
    ("FloodNetVQA", TRIGAP, None),
    ("AI2D_v2", COIN, "choice"),
    ("AOKVQA", COIN, "multi_vqa"),
    ("OKVQA", COIN, "multi_vqa"),
    ("ArtVQA", COIN, "exact"),
    ("MathVista_v2", COIN, "relaxed"),
    ("PathVQA", COIN, "exact"),
    ("PlantVillageVQA", COIN, "exact"),
    ("SLAKE", COIN, "exact"),
    ("VQARAD", COIN, "exact"),
    ("ACL_OCR_v2", MLLM_CL, "ocr_exact"),
    ("TQA", MLLM_CL, "choice"),
    ("StockQA", MLLM_CL, "finvis"),
]
FLEX_METRICS = {name: metric for name, _, metric in _TASKS if metric}


def _build_task(task_id, name, image_root):
    directory = FLEX_INSTRUCTION_ROOT / name
    test_file = directory / "test_3000.json"
    annotation = test_file
    evaluation = {
        "inference_args": [],
        "eval_args": ["--annotation-file", "{eval_annotation_path}"],
        "needs_conversion": False,
    }
    if name in FLEX_METRICS:
        evaluation["eval_task"] = "flex"
        evaluation["eval_args"].extend(["--dataset", "{name}"])
    if FLEX_METRICS.get(name) == "caption":
        annotation = directory / "val_coco_type_3000.json"
    elif name == "ScienceQA":
        annotation = directory / "eval_annotation"
        evaluation["eval_args"] = ["--base-dir", "{eval_annotation_path}"]

    return {
        "cur_task": task_id,
        "name": name,
        "batch_size": 4,
        "train_data_path": str(directory / "train.json"),
        "test_data_path": str(test_file),
        "eval_annotation_path": str(annotation),
        "image_folder": str(image_root),
        "output_dir": f"{CHECKPOINT_DIR}/FLEX/Task{task_id}_llava",
        "previous_task": f"{CHECKPOINT_DIR}/FLEX/Task{task_id - 1}_llava" if task_id else None,
        "eval": evaluation,
    }


FLEX_TASKS = [_build_task(i, name, root) for i, (name, root, _) in enumerate(_TASKS)]
