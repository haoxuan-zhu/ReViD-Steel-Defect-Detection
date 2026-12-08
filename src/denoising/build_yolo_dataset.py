#!/usr/bin/env python3
"""Build a deterministic, group-isolated Ultralytics detection dataset."""
# 模块说明：共用 VOC 解析与分组工具；文件名沿用数据工具名称，不在此启动 YOLO 训练。

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree

from audit_dataset import parse_sequence


CLASSES = (
    "zonglie",
    "jiaza",
    "mamianmakeng",
    "yanghuatiepi",
    "gunyin",
    "yiwuyaru",
    "huashang",
    "jieba",
    "qilie",
)
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ObjectAnnotation:
    category: str
    bbox: tuple[float, float, float, float]


@dataclass(frozen=True)
class Sample:
    stem: str
    image_path: Path
    xml_path: Path
    group: str
    width: int
    height: int
    objects: tuple[ObjectAnnotation, ...]
    duplicate_objects: tuple[ObjectAnnotation, ...] = ()

    @property
    def classes(self) -> frozenset[str]:
        return frozenset(obj.category for obj in self.objects)


@dataclass
class GroupStats:
    name: str
    stems: list[str]
    image_counts: Counter[str]
    object_counts: Counter[str]
    empty_images: int

    @property
    def image_count(self) -> int:
        return len(self.stems)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-train",
        type=Path,
        default=Path("dataset/raw/train"),
        help="Directory containing paired VOC images and XML files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("dataset/yolo"),
        help="New output directory; existing paths are never overwritten.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[20260719, 20260720],
        help="Seeds for independent deterministic group holdouts.",
    )
    parser.add_argument("--val-fraction", type=float, default=0.20)
    parser.add_argument(
        "--search-trials",
        type=int,
        default=20_000,
        help="Random group subsets evaluated per seed.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("hardlink", "symlink", "copy"),
        default="hardlink",
    )
    return parser.parse_args()


# 读取 VOC 图像尺寸、类别和 xyxy 标注；上层负责固定划分及文件身份校验。
def parse_voc(
    xml_path: Path,
) -> tuple[
    int,
    int,
    tuple[ObjectAnnotation, ...],
    tuple[ObjectAnnotation, ...],
]:
    root = ElementTree.parse(xml_path).getroot()
    width = int(root.findtext("size/width", "0"))
    height = int(root.findtext("size/height", "0"))
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid image size in {xml_path}: {(width, height)}")

    objects: list[ObjectAnnotation] = []
    duplicate_objects: list[ObjectAnnotation] = []
    seen_objects: set[ObjectAnnotation] = set()
    for obj in root.findall("object"):
        category = (obj.findtext("name") or "").strip()
        box = obj.find("bndbox")
        if category not in CLASS_TO_ID:
            raise ValueError(f"Unknown category {category!r} in {xml_path}")
        if box is None:
            raise ValueError(f"Missing bndbox in {xml_path}")
        coords = tuple(
            float(box.findtext(name, "nan"))
            for name in ("xmin", "ymin", "xmax", "ymax")
        )
        if not all(math.isfinite(value) for value in coords):
            raise ValueError(f"Non-finite bbox in {xml_path}: {coords}")
        x1, y1, x2, y2 = coords
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f"Non-positive bbox in {xml_path}: {coords}")
        annotation = ObjectAnnotation(category=category, bbox=coords)
        if annotation in seen_objects:
            duplicate_objects.append(annotation)
            continue
        seen_objects.add(annotation)
        objects.append(annotation)
    return width, height, tuple(objects), tuple(duplicate_objects)


# 由文件名提取来源组，用于避免同组图像同时进入训练与验证。
def group_for_stem(stem: str) -> str:
    sequence = parse_sequence(stem)
    return sequence["group"] if sequence is not None else f"unparsed|{stem}"


def load_samples(raw_train: Path) -> list[Sample]:
    if not raw_train.is_dir():
        raise FileNotFoundError(f"Raw training directory not found: {raw_train}")

    images: dict[str, Path] = {}
    xmls: dict[str, Path] = {}
    for path in raw_train.iterdir():
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            if path.stem in images:
                raise ValueError(f"Duplicate image stem: {path.stem}")
            images[path.stem] = path
        elif suffix == ".xml":
            if path.stem in xmls:
                raise ValueError(f"Duplicate XML stem: {path.stem}")
            xmls[path.stem] = path

    missing_xml = sorted(set(images) - set(xmls))
    missing_images = sorted(set(xmls) - set(images))
    if missing_xml or missing_images:
        raise ValueError(
            f"Unpaired files: missing_xml={missing_xml[:5]}, "
            f"missing_images={missing_images[:5]}"
        )

    samples: list[Sample] = []
    for stem in sorted(images):
        width, height, objects, duplicate_objects = parse_voc(xmls[stem])
        samples.append(
            Sample(
                stem=stem,
                image_path=images[stem].resolve(),
                xml_path=xmls[stem].resolve(),
                group=group_for_stem(stem),
                width=width,
                height=height,
                objects=objects,
                duplicate_objects=duplicate_objects,
            )
        )
    return samples


def aggregate_groups(samples: Iterable[Sample]) -> list[GroupStats]:
    groups: dict[str, GroupStats] = {}
    for sample in samples:
        group = groups.setdefault(
            sample.group,
            GroupStats(
                name=sample.group,
                stems=[],
                image_counts=Counter(),
                object_counts=Counter(),
                empty_images=0,
            ),
        )
        group.stems.append(sample.stem)
        group.image_counts.update(sample.classes)
        group.object_counts.update(obj.category for obj in sample.objects)
        group.empty_images += int(not sample.objects)
    for group in groups.values():
        group.stems.sort()
    return sorted(groups.values(), key=lambda item: item.name)


def sum_group_stats(groups: Iterable[GroupStats]) -> dict[str, object]:
    materialized = list(groups)
    image_counts: Counter[str] = Counter()
    object_counts: Counter[str] = Counter()
    for group in materialized:
        image_counts.update(group.image_counts)
        object_counts.update(group.object_counts)
    return {
        "images": sum(group.image_count for group in materialized),
        "empty_images": sum(group.empty_images for group in materialized),
        "class_images": dict(image_counts),
        "class_objects": dict(object_counts),
    }


def split_score(
    val_groups: list[GroupStats],
    totals: dict[str, object],
    val_fraction: float,
) -> float:
    val = sum_group_stats(val_groups)
    target_images = int(round(int(totals["images"]) * val_fraction))
    target_empty = int(totals["empty_images"]) * val_fraction
    score = 8.0 * abs(int(val["images"]) - target_images) / max(target_images, 1)
    score += (
        2.0
        * abs(int(val["empty_images"]) - target_empty)
        / max(target_empty, 1.0)
    )

    total_class_images = Counter(totals["class_images"])
    total_class_objects = Counter(totals["class_objects"])
    val_class_images = Counter(val["class_images"])
    val_class_objects = Counter(val["class_objects"])
    for category in CLASSES:
        target_class_images = total_class_images[category] * val_fraction
        target_class_objects = total_class_objects[category] * val_fraction
        score += (
            4.0
            * abs(val_class_images[category] - target_class_images)
            / max(target_class_images, 1.0)
        )
        score += (
            abs(val_class_objects[category] - target_class_objects)
            / max(target_class_objects, 1.0)
        )
        if val_class_images[category] == 0:
            score += 100.0
        if val_class_images[category] == total_class_images[category]:
            score += 100.0
    return score


def select_validation_groups(
    groups: list[GroupStats],
    val_fraction: float,
    seed: int,
    trials: int,
) -> tuple[set[str], float]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between zero and one")
    if trials <= 0:
        raise ValueError("search_trials must be positive")

    totals = sum_group_stats(groups)
    target_images = int(round(int(totals["images"]) * val_fraction))
    rng = random.Random(seed)
    best_groups: list[GroupStats] | None = None
    best_key: tuple[float, tuple[str, ...]] | None = None

    for _ in range(trials):
        ordered = groups.copy()
        rng.shuffle(ordered)
        cumulative = 0
        best_prefix_length = 1
        best_size_error = abs(target_images - ordered[0].image_count)
        for index, group in enumerate(ordered, start=1):
            cumulative += group.image_count
            error = abs(target_images - cumulative)
            if error < best_size_error:
                best_size_error = error
                best_prefix_length = index
            if cumulative > target_images and error > best_size_error:
                break
        candidate = ordered[:best_prefix_length]
        candidate_names = tuple(sorted(group.name for group in candidate))
        key = (split_score(candidate, totals, val_fraction), candidate_names)
        if best_key is None or key < best_key:
            best_key = key
            best_groups = candidate

    assert best_groups is not None and best_key is not None
    selected = {group.name for group in best_groups}
    if not selected or len(selected) == len(groups):
        raise RuntimeError("Degenerate group split")
    return selected, best_key[0]


def clip_and_normalize(
    sample: Sample,
    obj: ObjectAnnotation,
) -> tuple[str, dict[str, object] | None]:
    x1, y1, x2, y2 = obj.bbox
    clipped = (
        min(max(x1, 0.0), float(sample.width)),
        min(max(y1, 0.0), float(sample.height)),
        min(max(x2, 0.0), float(sample.width)),
        min(max(y2, 0.0), float(sample.height)),
    )
    cx1, cy1, cx2, cy2 = clipped
    if cx2 <= cx1 or cy2 <= cy1:
        raise ValueError(f"BBox collapsed after clipping in {sample.xml_path}: {clipped}")
    repair = None
    if clipped != obj.bbox:
        repair = {
            "stem": sample.stem,
            "category": obj.category,
            "original_bbox": list(obj.bbox),
            "clipped_bbox": list(clipped),
            "image_size": [sample.width, sample.height],
        }
    center_x = (cx1 + cx2) / (2.0 * sample.width)
    center_y = (cy1 + cy2) / (2.0 * sample.height)
    width = (cx2 - cx1) / sample.width
    height = (cy2 - cy1) / sample.height
    line = (
        f"{CLASS_TO_ID[obj.category]} {center_x:.8f} {center_y:.8f} "
        f"{width:.8f} {height:.8f}"
    )
    return line, repair


def materialize_image(source: Path, destination: Path, mode: str) -> None:
    if mode == "hardlink":
        os.link(source, destination)
    elif mode == "symlink":
        destination.symlink_to(source)
    else:
        shutil.copy2(source, destination)


def sha256_text(lines: list[str]) -> str:
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_summary(
    samples: list[Sample], val_groups: set[str], score: float
) -> dict[str, object]:
    train_samples = [sample for sample in samples if sample.group not in val_groups]
    val_samples = [sample for sample in samples if sample.group in val_groups]

    def summarize(items: list[Sample]) -> dict[str, object]:
        return {
            "images": len(items),
            "groups": len({item.group for item in items}),
            "empty_images": sum(not item.objects for item in items),
            "class_images": {
                name: sum(name in item.classes for item in items) for name in CLASSES
            },
            "class_objects": {
                name: sum(
                    obj.category == name for item in items for obj in item.objects
                )
                for name in CLASSES
            },
        }

    train_groups = {sample.group for sample in train_samples}
    actual_val_groups = {sample.group for sample in val_samples}
    overlap = train_groups & actual_val_groups
    if overlap:
        raise AssertionError(f"Group leakage detected: {sorted(overlap)[:5]}")
    return {
        "search_score": score,
        "train": summarize(train_samples),
        "val": summarize(val_samples),
        "group_overlap": 0,
    }


def write_split(
    stage: Path,
    final_output: Path,
    samples: list[Sample],
    seed: int,
    val_groups: set[str],
    score: float,
) -> dict[str, object]:
    split_dir = stage / "splits" / f"group_seed_{seed}"
    split_dir.mkdir(parents=True)
    train_lines = [
        str((final_output / "images" / "all" / sample.image_path.name).resolve())
        for sample in samples
        if sample.group not in val_groups
    ]
    val_lines = [
        str((final_output / "images" / "all" / sample.image_path.name).resolve())
        for sample in samples
        if sample.group in val_groups
    ]
    train_lines.sort()
    val_lines.sort()
    (split_dir / "train.txt").write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    (split_dir / "val.txt").write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    yaml_lines = [
        f"path: {final_output.resolve().as_posix()}",
        f"train: splits/group_seed_{seed}/train.txt",
        f"val: splits/group_seed_{seed}/val.txt",
        "names:",
    ]
    yaml_lines.extend(f"  {index}: {name}" for index, name in enumerate(CLASSES))
    (split_dir / "data.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    summary = split_summary(samples, val_groups, score)
    summary["seed"] = seed
    summary["train_manifest_sha256"] = sha256_text(train_lines)
    summary["val_manifest_sha256"] = sha256_text(val_lines)
    summary["validation_groups"] = sorted(val_groups)
    (split_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def build_dataset(args: argparse.Namespace) -> dict[str, object]:
    raw_train = args.raw_train.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("Seeds must be unique")

    samples = load_samples(raw_train)
    groups = aggregate_groups(samples)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=".yolo_build_", dir=output.parent))
    repairs: list[dict[str, object]] = []
    try:
        image_dir = stage / "images" / "all"
        label_dir = stage / "labels" / "all"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for sample in samples:
            materialize_image(
                sample.image_path,
                image_dir / sample.image_path.name,
                args.link_mode,
            )
            label_lines: list[str] = []
            for obj in sample.objects:
                line, repair = clip_and_normalize(sample, obj)
                label_lines.append(line)
                if repair is not None:
                    repairs.append(repair)
            label_payload = "\n".join(label_lines)
            if label_payload:
                label_payload += "\n"
            (label_dir / f"{sample.stem}.txt").write_text(
                label_payload, encoding="utf-8"
            )

        split_summaries: dict[str, object] = {}
        for seed in args.seeds:
            val_groups, score = select_validation_groups(
                groups,
                val_fraction=args.val_fraction,
                seed=seed,
                trials=args.search_trials,
            )
            split_summaries[str(seed)] = write_split(
                stage, output, samples, seed, val_groups, score
            )

        summary = {
            "raw_train": str(raw_train),
            "output": str(output),
            "link_mode": args.link_mode,
            "images": len(samples),
            "groups": len(groups),
            "classes": list(CLASSES),
            "duplicate_annotation_repairs": [
                {
                    "stem": sample.stem,
                    "xml_path": str(sample.xml_path),
                    "category": obj.category,
                    "bbox": list(obj.bbox),
                    "reason": "exact_duplicate_in_source_xml",
                }
                for sample in samples
                for obj in sample.duplicate_objects
            ],
            "bbox_repairs": repairs,
            "splits": split_summaries,
        }
        (stage / "build_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(stage, output)
        return summary
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def main() -> None:
    args = parse_args()
    summary = build_dataset(args)
    compact = {
        "images": summary["images"],
        "groups": summary["groups"],
        "duplicate_annotation_repairs": len(
            summary["duplicate_annotation_repairs"]
        ),
        "bbox_repairs": len(summary["bbox_repairs"]),
        "splits": {
            seed: {
                "train_images": value["train"]["images"],
                "val_images": value["val"]["images"],
                "group_overlap": value["group_overlap"],
            }
            for seed, value in summary["splits"].items()
        },
    }
    print(json.dumps(compact, ensure_ascii=False))


if __name__ == "__main__":
    main()
