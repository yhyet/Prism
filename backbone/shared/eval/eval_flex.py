# Adapted from RINC-CL/FLEX. Copyright (c) 2026 RINC-CL Contributors (MIT).
"""Local metrics for the FLEX v1.0.1 tasks not covered by Prism evaluators."""
import json
import re
import string
from pathlib import Path

from config.benchmarks.FLEX import FLEX_METRICS

from .eval_default import BaseEvaluator, ensure_dir, load_json, load_jsonl, write_text_result
from .eval_ucit import anls_single


_PUNCTUATION = str.maketrans({char: " " for char in string.punctuation})
_ARTICLES = {"a", "an", "the"}


def normalize_answer(text):
    words = str(text).lower().translate(_PUNCTUATION).split()
    return " ".join(word for word in words if word not in _ARTICLES)


def normalize_ocr_answer(text):
    value = str(text).lower().strip().replace("\n", " ")
    for pattern in (
        r"^the\s+(?:word|text)\s+[\"']?(.+?)[\"']?\s+is\s+(?:written|shown|visible).*",
        r"^the\s+(?:image|sign|text)\s+(?:says|reads)\s+[\"']?(.+?)[\"']?[.。]?$",
        r"^(?:it|this)\s+(?:says|reads)\s+[\"']?(.+?)[\"']?[.。]?$",
        r"^[\"'](.+?)[\"']$",
    ):
        match = re.search(pattern, value)
        if match:
            value = match.group(1).strip()
            break
    value = value.strip().strip("\"'`“”‘’")
    return " ".join(value.translate(_PUNCTUATION).split())


def normalize_finvis_answer(text):
    return str(text).lower().replace(" ", "").replace(".", "").strip()


def extract_choice(text):
    text = str(text).strip().upper()
    match = re.search(r"\b([A-E])\b", text)
    return match.group(1) if match else text[:1]


def extract_number(text):
    match = re.search(r"-?\d+(?:\.\d+)?", str(text).replace(",", ""))
    return float(match.group()) if match else None


def score_one(metric, pred, gt):
    if metric == "choice":
        return float(extract_choice(pred) == extract_choice(gt))
    if metric == "ocr_exact":
        return float(normalize_ocr_answer(pred) == normalize_ocr_answer(gt))
    if metric == "finvis":
        return float(normalize_finvis_answer(pred) == normalize_finvis_answer(gt))
    if metric == "gqa":
        # FLEX includes the answers directly, not GQA's testdev metadata.
        return float(pred.strip().lower() == gt.strip().lower())
    if metric == "relaxed":
        number, target = extract_number(pred), extract_number(gt)
        if number is not None and target is not None:
            if target == 0:
                return float(abs(number) < 1e-6)
            return float(abs(number - target) / abs(target) <= 0.05)

    pred, gt = normalize_answer(pred), normalize_answer(gt)
    if metric == "anls":
        score = anls_single(pred, [gt])
        return score if score >= 0.5 else 0.0
    if metric == "imagenet":
        return float(bool(pred) and pred == gt)
    return float(pred == gt)


def load_checked_predictions(test_file, result_file):
    """Require exactly one prediction per FLEX test question, independent of order."""
    questions = load_json(test_file)
    expected = {str(item["question_id"]) for item in questions}
    if len(expected) != len(questions):
        raise ValueError(f"Duplicate FLEX question IDs in {test_file}")
    rows = load_jsonl(result_file)
    predictions = {str(row["question_id"]): row["text"] for row in rows}
    duplicates = len(rows) - len(predictions)
    if duplicates or predictions.keys() != expected:
        raise ValueError(
            f"Invalid FLEX predictions in {result_file}: "
            f"missing={len(expected - predictions.keys())}, "
            f"unexpected={len(predictions.keys() - expected)}, duplicates={duplicates}"
        )
    return questions, predictions


def evaluate(annotation_file, result_file, metric):
    annotations, predictions = load_checked_predictions(annotation_file, result_file)
    scores = []
    for item in annotations:
        pred = predictions[str(item["question_id"])]
        answers = item.get("accepted_answers") or [item["answer"]]
        if metric == "imagenet":
            aliases = item.get("imagenet_words", "").split(",")
            answers = set(answers).union([item["answer"]], (word.strip() for word in aliases))
        if metric == "multi_vqa":
            # Repetitions are independent annotator votes, not duplicate aliases.
            normalized = normalize_answer(pred)
            matches = sum(normalized == normalize_answer(gt) for gt in answers)
            scores.append(min(1.0, matches / 3.0))
        else:
            scores.append(max(score_one(metric, pred, gt) for gt in answers))
    score = 100.0 * sum(scores) / len(scores) if scores else 0.0
    return {
        "samples": len(scores),
        "missing_predictions": len(annotations) - len(scores),
        "metric": metric,
        "score": score,
        "accuracy": score,
    }


def evaluate_caption(args):
    # COCO annotations use image IDs, not the question IDs used for inference.
    load_checked_predictions(Path(args.annotation_file).with_name("test_3000.json"), args.result_file)

    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    from .eval_caption import create_coco_type, merge_captions

    if not args.output_dir:
        raise ValueError("FLEX caption evaluation requires --output-dir")
    ensure_dir(args.output_dir)
    predictions, total = create_coco_type(args.annotation_file, args.result_file, args.output_dir)
    pairs_file = Path(args.output_dir) / "ans_gt.json"
    merge_captions(predictions, args.annotation_file, pairs_file)

    # Use the matched caption pairs directly: FLEX Vizcap omits COCO's category_id.
    # The release reports seven metrics and does not require SPICE model downloads.
    pairs = load_json(pairs_file)
    tokenizer = PTBTokenizer()
    refs = tokenizer.tokenize({
        i: [{"caption": text} for text in pair["ground_truth"]] for i, pair in enumerate(pairs)
    })
    preds = tokenizer.tokenize({i: [{"caption": pair["pred"]}] for i, pair in enumerate(pairs)})
    bleu, _ = Bleu(4).compute_score(refs, preds)
    scores = [
        *bleu,
        Meteor().compute_score(refs, preds)[0],
        Rouge().compute_score(refs, preds)[0],
        Cider().compute_score(refs, preds)[0],
    ]
    names = ["Bleu_1", "Bleu_2", "Bleu_3", "Bleu_4", "METEOR", "ROUGE_L", "CIDEr"]
    average = 100 * sum(scores) / len(scores)
    summary = f"Samples: {total}\n"
    summary += "".join(f"{name}: {score * 100:.2f}\n" for name, score in zip(names, scores))
    summary += f"Average: {average:.2f}\n"
    print(summary)
    write_text_result(args.output_dir, summary)
    return {"samples": total, "accuracy": average}


class FLEXEvaluator(BaseEvaluator):
    name = "flex"
    help_text = "Evaluate FLEX predictions using the released task-specific metric"

    def add_arguments(self, parser):
        parser.add_argument("--annotation-file", required=True)
        parser.add_argument("--result-file", required=True)
        parser.add_argument("--output-dir")
        parser.add_argument("--dataset", choices=FLEX_METRICS, required=True)

    def evaluate(self, args):
        metric = FLEX_METRICS[args.dataset]
        if metric == "caption":
            return evaluate_caption(args)
        result = evaluate(args.annotation_file, args.result_file, metric)
        summary = (
            f"Dataset: {args.dataset}\nMetric: {metric}\n"
            f"Samples: {result['samples']}\nAccuracy: {result['accuracy']:.2f}%\n"
            f"Missing predictions: {result['missing_predictions']}\n"
        )
        print(summary)
        write_text_result(args.output_dir, summary)
        if args.output_dir:
            path = Path(args.output_dir) / "flex_eval.json"
            path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result
