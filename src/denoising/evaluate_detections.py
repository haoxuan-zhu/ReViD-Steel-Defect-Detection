#!/usr/bin/env python3
"""Evaluate submission-style detections on a fixed validation manifest."""
# 模块说明：检测匹配及诊断工具；正式本地综合分调用 native_metrics.py 的八类 COCO AP50 口径。

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Iterable

from audit_dataset import parse_sequence
from build_yolo_dataset import CLASSES, load_samples


@dataclass(frozen=True)
class GroundTruth:
    uid: str
    image_id: str
    category: str
    bbox: tuple[float, float, float, float]
    projected_min_side: float


@dataclass(frozen=True)
class Prediction:
    image_id: str
    category: str
    bbox: tuple[float, float, float, float]
    score: float


@dataclass(frozen=True)
class Match:
    prediction: Prediction
    ground_truth_uid: str | None
    best_iou_same_class: float

    @property
    def is_true_positive(self) -> bool:
        return self.ground_truth_uid is not None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("dataset/yolo/splits/group_seed_20260719/val.txt"),
    )
    parser.add_argument("--raw-train", type=Path, default=Path("dataset/raw/train"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--score-threshold", type=float, default=0.001)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=[0.001, 0.01, 0.05, 0.10, 0.20, 0.30, 0.50],
    )
    parser.add_argument("--input-long-side", type=int, default=1536)
    parser.add_argument("--top-k-errors", type=int, default=20)
    return parser.parse_args()


# 输入为绝对坐标 xyxy；零交集时面积按零处理。
def box_iou(
    left: tuple[float, float, float, float],
    right: tuple[float, float, float, float],
) -> float:
    intersection_width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    intersection_height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    intersection = intersection_width * intersection_height
    left_area = max(0.0, left[2] - left[0]) * max(0.0, left[3] - left[1])
    right_area = max(0.0, right[2] - right[0]) * max(0.0, right[3] - right[1])
    union = left_area + right_area - intersection
    return intersection / union if union > 0.0 else 0.0


def read_manifest(path: Path) -> list[str]:
    stems = [
        Path(line.strip()).stem
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(stems) != len(set(stems)):
        raise ValueError(f"Duplicate image stems in manifest: {path}")
    if not stems:
        raise ValueError(f"Empty manifest: {path}")
    return stems


def load_ground_truths(
    raw_train: Path,
    image_ids: list[str],
    input_long_side: int,
) -> list[GroundTruth]:
    if input_long_side <= 0:
        raise ValueError("input_long_side must be positive")
    sample_by_stem = {sample.stem: sample for sample in load_samples(raw_train)}
    missing = sorted(set(image_ids) - set(sample_by_stem))
    if missing:
        raise ValueError(f"Manifest images missing from raw training data: {missing[:5]}")

    ground_truths: list[GroundTruth] = []
    for image_id in image_ids:
        sample = sample_by_stem[image_id]
        scale = input_long_side / max(sample.width, sample.height)
        for index, obj in enumerate(sample.objects):
            x1, y1, x2, y2 = obj.bbox
            clipped = (
                min(max(x1, 0.0), float(sample.width)),
                min(max(y1, 0.0), float(sample.height)),
                min(max(x2, 0.0), float(sample.width)),
                min(max(y2, 0.0), float(sample.height)),
            )
            ground_truths.append(
                GroundTruth(
                    uid=f"{image_id}|{obj.category}|{index}",
                    image_id=image_id,
                    category=obj.category,
                    bbox=clipped,
                    projected_min_side=(
                        min(clipped[2] - clipped[0], clipped[3] - clipped[1])
                        * scale
                    ),
                )
            )
    return ground_truths


def load_predictions(path: Path, allowed_images: set[str]) -> list[Prediction]:
    text = path.read_text(encoding="utf-8")
    if text.lstrip().startswith("["):
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list):
        raise ValueError("Predictions must be a JSON list or JSON Lines records")

    predictions: list[Prediction] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Prediction {index} is not an object")
        image_id = Path(str(record.get("image_id", ""))).stem
        category = str(record.get("category_name", ""))
        raw_box = record.get("bbox")
        if image_id not in allowed_images:
            raise ValueError(
                f"Prediction {index} references non-manifest image {image_id!r}"
            )
        if category not in CLASSES:
            raise ValueError(f"Prediction {index} has unknown category {category!r}")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            raise ValueError(
                f"Prediction {index} bbox must be [xmin,ymin,xmax,ymax]"
            )
        box = tuple(float(value) for value in raw_box)
        score = float(record.get("score"))
        if not all(math.isfinite(value) for value in (*box, score)):
            raise ValueError(f"Prediction {index} contains non-finite values")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError(f"Prediction {index} has a non-positive bbox")
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Prediction {index} score is outside [0,1]")
        predictions.append(Prediction(image_id, category, box, score))
    return predictions


# 按置信度顺序做同类一对一 GT 匹配，同一 GT 不会被重复计为 TP。
def match_class(
    ground_truths: Iterable[GroundTruth],
    predictions: Iterable[Prediction],
    iou_threshold: float,
) -> tuple[list[Match], set[str]]:
    if not 0.0 < iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be in (0,1]")
    gt_by_image: dict[str, list[GroundTruth]] = defaultdict(list)
    for ground_truth in ground_truths:
        gt_by_image[ground_truth.image_id].append(ground_truth)

    matched_uids: set[str] = set()
    matches: list[Match] = []
    ordered = sorted(
        predictions,
        key=lambda item: (-item.score, item.image_id, item.bbox),
    )
    for prediction in ordered:
        candidates = gt_by_image.get(prediction.image_id, [])
        scored = sorted(
            ((box_iou(prediction.bbox, item.bbox), item) for item in candidates),
            key=lambda item: (-item[0], item[1].uid),
        )
        best_iou = scored[0][0] if scored else 0.0
        selected = next(
            (
                item
                for overlap, item in scored
                if overlap >= iou_threshold and item.uid not in matched_uids
            ),
            None,
        )
        if selected is not None:
            matched_uids.add(selected.uid)
        matches.append(
            Match(
                prediction=prediction,
                ground_truth_uid=selected.uid if selected is not None else None,
                best_iou_same_class=best_iou,
            )
        )
    return matches, matched_uids


def prf(tp: int, fp: int, fn: int) -> dict[str, float | int]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def metrics_at_threshold(
    matches: list[Match],
    ground_truth_count: int,
    threshold: float,
) -> dict[str, float | int]:
    selected = [item for item in matches if item.prediction.score >= threshold]
    tp = sum(item.is_true_positive for item in selected)
    return prf(tp, len(selected) - tp, ground_truth_count - tp)


def average_precision_101(
    matches: list[Match], ground_truth_count: int
) -> float | None:
    if ground_truth_count == 0:
        return None
    tp = 0
    fp = 0
    curve: list[tuple[float, float]] = []
    for item in matches:
        tp += int(item.is_true_positive)
        fp += int(not item.is_true_positive)
        curve.append((tp / ground_truth_count, tp / (tp + fp)))
    return sum(
        max(
            (precision for recall, precision in curve if recall >= target),
            default=0.0,
        )
        for target in (index / 100.0 for index in range(101))
    ) / 101.0


def best_f1_threshold(
    matches: list[Match], ground_truth_count: int
) -> dict[str, float | int]:
    ordered = sorted(matches, key=lambda item: -item.prediction.score)
    best_key: tuple[float, float, float] | None = None
    best_metrics: dict[str, float | int] | None = None
    tp = 0
    fp = 0
    for threshold, score_matches in groupby(
        ordered, key=lambda item: item.prediction.score
    ):
        for item in score_matches:
            tp += int(item.is_true_positive)
            fp += int(not item.is_true_positive)
        metrics = prf(tp, fp, ground_truth_count - tp)
        key = (float(metrics["f1"]), float(metrics["precision"]), threshold)
        if best_key is None or key > best_key:
            best_key = key
            best_metrics = metrics
    if best_key is None or best_metrics is None:
        return {"threshold": 1.0, **prf(0, 0, ground_truth_count)}
    return {"threshold": best_key[2], **best_metrics}


def precision_at_recall_targets(
    matches: list[Match],
    ground_truth_count: int,
    targets: tuple[float, ...] = (0.8, 0.85, 0.9),
) -> dict[str, dict[str, float | int | bool | None]]:
    """Return interpolated precision at deploy-relevant recall targets."""
    if ground_truth_count < 0:
        raise ValueError("ground_truth_count must be non-negative")
    if any(not 0.0 <= target <= 1.0 for target in targets):
        raise ValueError("recall targets must be in [0,1]")

    ordered = sorted(
        matches,
        key=lambda item: (
            -item.prediction.score,
            item.prediction.category,
            item.prediction.image_id,
            item.prediction.bbox,
        ),
    )
    points: list[dict[str, float | int]] = []
    tp = 0
    fp = 0
    for score, score_matches in groupby(
        ordered, key=lambda item: item.prediction.score
    ):
        for item in score_matches:
            tp += int(item.is_true_positive)
            fp += int(not item.is_true_positive)
        recall = tp / ground_truth_count if ground_truth_count else 0.0
        points.append(
            {
                "score_threshold": score,
                "tp": tp,
                "fp": fp,
                "fn": ground_truth_count - tp,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": recall,
            }
        )

    maximum_recall = max(
        (float(point["recall"]) for point in points), default=0.0
    )
    result: dict[str, dict[str, float | int | bool | None]] = {}
    for target in targets:
        feasible = [
            point for point in points if float(point["recall"]) >= target
        ]
        key = str(target)
        if not feasible:
            result[key] = {
                "target_recall": target,
                "feasible": False,
                "maximum_recall": maximum_recall,
                "precision": None,
                "achieved_recall": maximum_recall,
                "score_threshold": None,
            }
            continue
        best = max(
            feasible,
            key=lambda point: (
                float(point["precision"]),
                float(point["score_threshold"]),
                float(point["recall"]),
            ),
        )
        result[key] = {
            "target_recall": target,
            "feasible": True,
            "maximum_recall": maximum_recall,
            "precision": best["precision"],
            "achieved_recall": best["recall"],
            "score_threshold": best["score_threshold"],
            "tp": best["tp"],
            "fp": best["fp"],
            "fn": best["fn"],
        }
    return result


def size_bucket(value: float) -> str:
    if value < 8.0:
        return "lt_8"
    if value < 16.0:
        return "8_to_16"
    if value < 32.0:
        return "16_to_32"
    return "ge_32"


def ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def build_report(
    image_ids: list[str],
    ground_truths: list[GroundTruth],
    predictions: list[Prediction],
    iou_threshold: float,
    score_threshold: float,
    thresholds: list[float],
    input_long_side: int,
    top_k_errors: int,
) -> dict[str, object]:
    gt_by_class: dict[str, list[GroundTruth]] = defaultdict(list)
    pred_by_class: dict[str, list[Prediction]] = defaultdict(list)
    for item in ground_truths:
        gt_by_class[item.category].append(item)
    for item in predictions:
        pred_by_class[item.category].append(item)

    matches_by_class: dict[str, list[Match]] = {}
    matched_at_threshold: set[str] = set()
    per_class: dict[str, dict[str, object]] = {}
    micro_counts = Counter()
    false_positives: list[dict[str, object]] = []
    for category in CLASSES:
        matches, _ = match_class(
            gt_by_class[category], pred_by_class[category], iou_threshold
        )
        matches_by_class[category] = matches
        selected = [
            item for item in matches if item.prediction.score >= score_threshold
        ]
        matched_at_threshold.update(
            item.ground_truth_uid
            for item in selected
            if item.ground_truth_uid is not None
        )
        current = metrics_at_threshold(
            matches, len(gt_by_class[category]), score_threshold
        )
        micro_counts.update(
            {key: int(current[key]) for key in ("tp", "fp", "fn")}
        )
        per_class[category] = {
            "ground_truths": len(gt_by_class[category]),
            "predictions": len(pred_by_class[category]),
            "ap_101pt": average_precision_101(
                matches, len(gt_by_class[category])
            ),
            "at_score_threshold": current,
            "best_f1": best_f1_threshold(matches, len(gt_by_class[category])),
            "precision_at_recall": precision_at_recall_targets(
                matches, len(gt_by_class[category])
            ),
            "threshold_curve": {
                str(value): metrics_at_threshold(
                    matches, len(gt_by_class[category]), value
                )
                for value in thresholds
            },
        }
        false_positives.extend(
            {
                **asdict(item.prediction),
                "bbox": list(item.prediction.bbox),
                "best_iou_same_class": item.best_iou_same_class,
            }
            for item in selected
            if not item.is_true_positive
        )

    micro = prf(micro_counts["tp"], micro_counts["fp"], micro_counts["fn"])
    aps = [
        float(value["ap_101pt"])
        for value in per_class.values()
        if value["ap_101pt"] is not None
    ]
    classes_with_ground_truth = [
        value for value in per_class.values() if int(value["ground_truths"]) > 0
    ]
    macro_f1 = (
        sum(
            float(value["at_score_threshold"]["f1"])
            for value in classes_with_ground_truth
        )
        / len(classes_with_ground_truth)
        if classes_with_ground_truth
        else None
    )
    macro_best_f1 = (
        sum(float(value["best_f1"]["f1"]) for value in classes_with_ground_truth)
        / len(classes_with_ground_truth)
        if classes_with_ground_truth
        else None
    )
    micro_matches = sorted(
        (item for matches in matches_by_class.values() for item in matches),
        key=lambda item: (
            -item.prediction.score,
            item.prediction.category,
            item.prediction.image_id,
            item.prediction.bbox,
        ),
    )
    overall: dict[str, object] = {
        "at_score_threshold": micro,
        "f1_at_score_threshold": {
            "micro": micro["f1"],
            "macro": macro_f1,
            "macro_class_count": len(classes_with_ground_truth),
        },
        "macro_best_f1": macro_best_f1,
        "precision_at_recall_micro": precision_at_recall_targets(
            micro_matches, len(ground_truths)
        ),
        "macro_ap_101pt": sum(aps) / len(aps) if aps else None,
        "threshold_curve_micro": {},
    }
    threshold_curve_micro: dict[str, object] = {}
    for threshold in thresholds:
        counts = Counter()
        for category in CLASSES:
            current = metrics_at_threshold(
                matches_by_class[category], len(gt_by_class[category]), threshold
            )
            counts.update(
                {key: int(current[key]) for key in ("tp", "fp", "fn")}
            )
        threshold_curve_micro[str(threshold)] = prf(
            counts["tp"], counts["fp"], counts["fn"]
        )
    overall["threshold_curve_micro"] = threshold_curve_micro

    size_counts: dict[str, Counter[str]] = defaultdict(Counter)
    size_counts_by_class: dict[str, dict[str, Counter[str]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    for item in ground_truths:
        bucket = size_bucket(item.projected_min_side)
        matched = item.uid in matched_at_threshold
        size_counts[bucket].update(total=1, matched=int(matched))
        size_counts_by_class[item.category][bucket].update(
            total=1, matched=int(matched)
        )
    size_recall = {
        bucket: {
            "ground_truths": counts["total"],
            "matched": counts["matched"],
            "recall": ratio(counts["matched"], counts["total"]),
        }
        for bucket, counts in sorted(size_counts.items())
    }
    size_recall_by_class = {
        category: {
            bucket: {
                "ground_truths": counts["total"],
                "matched": counts["matched"],
                "recall": ratio(counts["matched"], counts["total"]),
            }
            for bucket, counts in sorted(buckets.items())
        }
        for category, buckets in sorted(size_counts_by_class.items())
    }

    gt_images = Counter(item.image_id for item in ground_truths)
    empty_images = {image_id for image_id in image_ids if gt_images[image_id] == 0}
    empty_thresholds: dict[str, object] = {}
    for threshold in thresholds:
        counts = Counter(
            item.image_id
            for item in predictions
            if item.score >= threshold and item.image_id in empty_images
        )
        total_predictions = sum(counts.values())
        images_with_fp = len(counts)
        empty_thresholds[str(threshold)] = {
            "empty_images": len(empty_images),
            "images_with_false_positive": images_with_fp,
            "any_false_positive_rate": ratio(images_with_fp, len(empty_images)),
            "false_positives": total_predictions,
            "false_positives_per_empty_image": ratio(
                total_predictions, len(empty_images)
            ),
        }

    image_group = {}
    for image_id in image_ids:
        sequence = parse_sequence(image_id)
        image_group[image_id] = (
            f"{sequence['scheme']}|{sequence['camera']}"
            if sequence
            else "unparsed"
        )
    group_counts: dict[str, Counter[str]] = defaultdict(Counter)
    for image_id in image_ids:
        group_counts[image_group[image_id]]["images"] += 1
    for category in CLASSES:
        for item in matches_by_class[category]:
            if item.prediction.score < score_threshold:
                continue
            key = "tp" if item.is_true_positive else "fp"
            group_counts[image_group[item.prediction.image_id]][key] += 1
    for item in ground_truths:
        if item.uid not in matched_at_threshold:
            group_counts[image_group[item.image_id]]["fn"] += 1
    group_metrics = {
        group: {
            "images": counts["images"],
            **prf(counts["tp"], counts["fp"], counts["fn"]),
        }
        for group, counts in sorted(group_counts.items())
    }

    pred_by_image_class: dict[tuple[str, str], list[Prediction]] = defaultdict(list)
    for item in predictions:
        pred_by_image_class[(item.image_id, item.category)].append(item)
    false_negatives = []
    for item in ground_truths:
        if item.uid in matched_at_threshold:
            continue
        candidates = pred_by_image_class[(item.image_id, item.category)]
        best = max(
            (
                (box_iou(item.bbox, prediction.bbox), prediction.score)
                for prediction in candidates
            ),
            default=(0.0, 0.0),
        )
        false_negatives.append(
            {
                **asdict(item),
                "bbox": list(item.bbox),
                "best_prediction_iou": best[0],
                "best_prediction_score": best[1],
            }
        )

    false_positives.sort(
        key=lambda item: (-float(item["score"]), str(item["image_id"]))
    )
    false_negatives.sort(
        key=lambda item: (
            float(item["projected_min_side"]),
            str(item["category"]),
            str(item["image_id"]),
        )
    )
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "bbox_format": "xyxy",
            "matching": "per-class greedy by descending score",
            "iou_threshold": iou_threshold,
            "score_threshold": score_threshold,
            "ap": "101-point interpolated AP at the configured IoU threshold",
            "precision_at_recall": (
                "maximum precision over score thresholds whose recall reaches "
                "the target; equal-score predictions are grouped"
            ),
            "input_long_side_for_size_buckets": input_long_side,
            "size_buckets_projected_min_side_px": [0, 8, 16, 32, "inf"],
        },
        "counts": {
            "images": len(image_ids),
            "ground_truths": len(ground_truths),
            "predictions": len(predictions),
        },
        "overall": overall,
        "per_class": per_class,
        "size_recall": size_recall,
        "size_recall_by_class": size_recall_by_class,
        "empty_image_false_positives": empty_thresholds,
        "group_metrics_at_score_threshold": group_metrics,
        "error_samples": {
            "highest_score_false_positives": false_positives[:top_k_errors],
            "smallest_projected_false_negatives": false_negatives[:top_k_errors],
        },
    }


def main() -> None:
    args = parse_args()
    for value in [args.score_threshold, *args.thresholds]:
        if not 0.0 <= value <= 1.0:
            raise ValueError("score thresholds must be in [0,1]")
    if args.top_k_errors < 0:
        raise ValueError("top_k_errors must be non-negative")
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {args.output}")

    image_ids = read_manifest(args.manifest)
    ground_truths = load_ground_truths(
        args.raw_train,
        image_ids,
        input_long_side=args.input_long_side,
    )
    predictions = load_predictions(args.predictions, set(image_ids))
    report = build_report(
        image_ids=image_ids,
        ground_truths=ground_truths,
        predictions=predictions,
        iou_threshold=args.iou_threshold,
        score_threshold=args.score_threshold,
        thresholds=sorted(set(args.thresholds)),
        input_long_side=args.input_long_side,
        top_k_errors=args.top_k_errors,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "images": report["counts"]["images"],
                "ground_truths": report["counts"]["ground_truths"],
                "predictions": report["counts"]["predictions"],
                "metrics": report["overall"]["at_score_threshold"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
