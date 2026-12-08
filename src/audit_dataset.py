#!/usr/bin/env python3
"""Audit VOC annotations and sequence structure directly inside dataset ZIPs."""
# 模块说明：原始图片与 XML 的只读审计工具；训练入口实际使用随包固定划分。

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from xml.etree import ElementTree
from zipfile import ZipFile


IMAGE_SUFFIXES = {".jpg", ".jpeg"}
OLD_NAME_RE = re.compile(
    r"^(?P<lot>\d+)[-_]Raw(?P<camera>\d+)[-_]f_(?P<frame>\d+)$",
    re.IGNORECASE,
)
UUID_NAME_RE = re.compile(
    r"^(?P<lot>C\d+)_V(?P<camera>\d+)_F(?P<frame>\d+)(?:_|$)",
    re.IGNORECASE,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-zip", type=Path, default=Path("dataset/train.zip"))
    parser.add_argument("--test-zip", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/audits/dataset_audit.json"),
    )
    return parser.parse_args()


def choose_test_zip(train_zip: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    candidates = sorted(
        path for path in train_zip.parent.glob("*.zip") if path.resolve() != train_zip.resolve()
    )
    if len(candidates) != 1:
        names = ", ".join(str(path) for path in candidates) or "none"
        raise RuntimeError(
            "Expected exactly one non-training ZIP beside the training ZIP; "
            f"found: {names}. Pass --test-zip explicitly."
        )
    return candidates[0]


def quantile(values: Iterable[float], q: float) -> float | None:
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return float(ordered[lower] * (1.0 - weight) + ordered[upper] * weight)


def distribution(values: Iterable[float]) -> dict[str, float | int | None]:
    materialized = list(values)
    return {
        "count": len(materialized),
        "min": min(materialized) if materialized else None,
        "p10": quantile(materialized, 0.10),
        "median": quantile(materialized, 0.50),
        "p90": quantile(materialized, 0.90),
        "max": max(materialized) if materialized else None,
    }


def projected_scale_summary(values: Iterable[float]) -> dict[str, dict[str, Any]]:
    """Project source-pixel lengths after resizing the 4096 px long side."""
    source = list(values)
    summaries: dict[str, dict[str, Any]] = {}
    for target_long_side in (1024, 1536, 2048):
        scale = target_long_side / 4096.0
        projected = [value * scale for value in source]
        summaries[str(target_long_side)] = {
            "distribution_px": distribution(projected),
            "count_lt_px": {
                str(threshold): sum(value < threshold for value in projected)
                for threshold in (4, 8, 12, 16)
            },
        }
    return summaries


def parse_sequence(stem: str) -> dict[str, Any] | None:
    match = OLD_NAME_RE.match(stem)
    if match:
        lot = match.group("lot")
        camera = f"Raw{int(match.group('camera')):02d}"
        frame = int(match.group("frame"))
        return {
            "scheme": "legacy",
            "lot": lot,
            "camera": camera,
            "group": f"legacy|{lot}|{camera}",
            "semantic_key": f"{lot}-{camera}-f_{frame:05d}",
            "frame": frame,
        }

    match = UUID_NAME_RE.match(stem)
    if match:
        lot = match.group("lot").upper()
        camera = f"V{int(match.group('camera')):02d}"
        frame = int(match.group("frame"))
        return {
            "scheme": "uuid",
            "lot": lot,
            "camera": camera,
            "group": f"uuid|{lot}|{camera}",
            "semantic_key": f"{lot}_{camera}_F{frame:05d}",
            "frame": frame,
        }
    return None


def decode_xml(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("xml", raw, 0, len(raw), "unsupported XML encoding")


def archive_manifest(path: Path) -> tuple[list[str], list[str]]:
    with ZipFile(path) as archive:
        names = [name for name in archive.namelist() if not name.endswith("/")]
    images = sorted(
        name for name in names if Path(name).suffix.lower() in IMAGE_SUFFIXES
    )
    xmls = sorted(name for name in names if Path(name).suffix.lower() == ".xml")
    return images, xmls


def audit_train(path: Path) -> tuple[dict[str, Any], dict[str, set[str]]]:
    images, xmls = archive_manifest(path)
    objects_per_image: list[int] = []
    class_object_counts: Counter[str] = Counter()
    class_image_counts: Counter[str] = Counter()
    image_class_cardinality: Counter[int] = Counter()
    sqrt_areas: list[float] = []
    min_sides: list[float] = []
    relative_areas: list[float] = []
    width_by_class: dict[str, list[float]] = defaultdict(list)
    height_by_class: dict[str, list[float]] = defaultdict(list)
    sqrt_area_by_class: dict[str, list[float]] = defaultdict(list)
    min_side_by_class: dict[str, list[float]] = defaultdict(list)
    relative_area_by_class: dict[str, list[float]] = defaultdict(list)
    elongation_by_class: dict[str, list[float]] = defaultdict(list)
    center_x_by_class: dict[str, list[float]] = defaultdict(list)
    center_y_by_class: dict[str, list[float]] = defaultdict(list)
    orientation_by_class: dict[str, Counter[str]] = defaultdict(Counter)
    objects_per_positive_image_by_class: dict[str, list[int]] = defaultdict(list)
    out_of_bounds: list[dict[str, Any]] = []
    image_classes: dict[str, set[str]] = {}
    dimensions: Counter[tuple[int, int, int]] = Counter()

    with ZipFile(path) as archive:
        for xml_name in xmls:
            root = ElementTree.fromstring(decode_xml(archive.read(xml_name)))
            filename = root.findtext("filename") or f"{Path(xml_name).stem}.jpg"
            stem = Path(filename).stem
            width = int(root.findtext("size/width", "0"))
            height = int(root.findtext("size/height", "0"))
            depth = int(root.findtext("size/depth", "0"))
            dimensions[(width, height, depth)] += 1

            classes: set[str] = set()
            class_counts_in_image: Counter[str] = Counter()
            object_count = 0
            for obj in root.findall("object"):
                category = (obj.findtext("name") or "").strip()
                box = obj.find("bndbox")
                if not category or box is None:
                    raise ValueError(f"Malformed object in {xml_name}")
                x1 = float(box.findtext("xmin", "nan"))
                y1 = float(box.findtext("ymin", "nan"))
                x2 = float(box.findtext("xmax", "nan"))
                y2 = float(box.findtext("ymax", "nan"))
                if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                    raise ValueError(f"Non-finite box in {xml_name}")

                box_width = x2 - x1
                box_height = y2 - y1
                if box_width <= 0 or box_height <= 0:
                    raise ValueError(f"Non-positive box in {xml_name}: {(x1, y1, x2, y2)}")

                classes.add(category)
                class_counts_in_image[category] += 1
                class_object_counts[category] += 1
                object_count += 1
                area = box_width * box_height
                sqrt_areas.append(math.sqrt(area))
                min_sides.append(min(box_width, box_height))
                relative_areas.append(area / (width * height))
                width_by_class[category].append(box_width)
                height_by_class[category].append(box_height)
                sqrt_area_by_class[category].append(math.sqrt(area))
                min_side_by_class[category].append(min(box_width, box_height))
                relative_area_by_class[category].append(area / (width * height))
                elongation_by_class[category].append(
                    max(box_width, box_height) / min(box_width, box_height)
                )
                center_x_by_class[category].append((x1 + x2) / (2.0 * width))
                center_y_by_class[category].append((y1 + y2) / (2.0 * height))
                ratio = box_width / box_height
                if ratio >= 2.0:
                    orientation_by_class[category]["wide"] += 1
                elif ratio <= 0.5:
                    orientation_by_class[category]["tall"] += 1
                else:
                    orientation_by_class[category]["compact"] += 1
                if x1 < 0 or y1 < 0 or x2 > width or y2 > height:
                    out_of_bounds.append(
                        {
                            "image": filename,
                            "xml": xml_name,
                            "category": category,
                            "bbox": [x1, y1, x2, y2],
                            "image_size": [width, height],
                        }
                    )

            image_classes[stem] = classes
            objects_per_image.append(object_count)
            image_class_cardinality[len(classes)] += 1
            for category in classes:
                class_image_counts[category] += 1
            for category, count in class_counts_in_image.items():
                objects_per_positive_image_by_class[category].append(count)

    image_stems = {Path(name).stem for name in images}
    xml_stems = {Path(name).stem for name in xmls}
    sequence_counts: Counter[str] = Counter()
    semantic_members: dict[str, list[str]] = defaultdict(list)
    for stem in sorted(image_stems):
        sequence = parse_sequence(stem)
        if sequence is None:
            sequence_counts["unparsed"] += 1
            continue
        sequence_counts[sequence["scheme"]] += 1
        semantic_members[sequence["semantic_key"]].append(stem)

    class_image_counts_by_camera: dict[str, Counter[str]] = defaultdict(Counter)
    for stem, classes in image_classes.items():
        sequence = parse_sequence(stem)
        camera_key = (
            f"{sequence['scheme']}|{sequence['camera']}"
            if sequence is not None
            else "unparsed"
        )
        for category in classes:
            class_image_counts_by_camera[category][camera_key] += 1

    class_bbox_stats: dict[str, dict[str, Any]] = {}
    for category in sorted(class_object_counts):
        class_bbox_stats[category] = {
            "width_px": distribution(width_by_class[category]),
            "height_px": distribution(height_by_class[category]),
            "sqrt_area_px": distribution(sqrt_area_by_class[category]),
            "min_side_px": distribution(min_side_by_class[category]),
            "relative_area": distribution(relative_area_by_class[category]),
            "relative_area_lt_0_001": sum(
                value < 0.001 for value in relative_area_by_class[category]
            ),
            "elongation": distribution(elongation_by_class[category]),
            "normalized_center_x": distribution(center_x_by_class[category]),
            "normalized_center_y": distribution(center_y_by_class[category]),
            "orientation": dict(sorted(orientation_by_class[category].items())),
            "objects_per_positive_image": distribution(
                objects_per_positive_image_by_class[category]
            ),
            "projected_min_side_by_long_side": projected_scale_summary(
                min_side_by_class[category]
            ),
        }

    summary = {
        "archive": str(path),
        "archive_bytes": path.stat().st_size,
        "images": len(images),
        "xml_files": len(xmls),
        "missing_xml_for_images": sorted(image_stems - xml_stems),
        "missing_images_for_xml": sorted(xml_stems - image_stems),
        "dimensions": [
            {"width": w, "height": h, "depth": d, "count": count}
            for (w, h, d), count in sorted(dimensions.items())
        ],
        "objects": sum(class_object_counts.values()),
        "objects_per_image": distribution(objects_per_image),
        "empty_images": sum(count for n, count in image_class_cardinality.items() if n == 0),
        "single_class_images": image_class_cardinality[1],
        "multi_class_images": sum(
            count for n, count in image_class_cardinality.items() if n > 1
        ),
        "class_object_counts": dict(sorted(class_object_counts.items())),
        "class_image_counts": dict(sorted(class_image_counts.items())),
        "bbox_sqrt_area_px": distribution(sqrt_areas),
        "bbox_min_side_px": distribution(min_sides),
        "bbox_relative_area": distribution(relative_areas),
        "bbox_relative_area_lt_0_001": sum(value < 0.001 for value in relative_areas),
        "projected_min_side_by_long_side": projected_scale_summary(min_sides),
        "median_elongation_by_class": {
            category: quantile(values, 0.5)
            for category, values in sorted(elongation_by_class.items())
        },
        "class_bbox_stats": class_bbox_stats,
        "class_image_counts_by_camera": {
            category: dict(sorted(counts.items()))
            for category, counts in sorted(class_image_counts_by_camera.items())
        },
        "out_of_bounds": out_of_bounds,
        "filename_schemes": dict(sorted(sequence_counts.items())),
        "duplicate_semantic_keys": {
            key: members
            for key, members in sorted(semantic_members.items())
            if len(members) > 1
        },
    }
    return summary, image_classes


def audit_sequences(
    train_images: list[str],
    test_images: list[str],
    image_classes: dict[str, set[str]],
) -> dict[str, Any]:
    train_by_group: dict[str, list[tuple[int, str]]] = defaultdict(list)
    test_parsed: list[tuple[str, dict[str, Any]]] = []
    train_semantic_keys: set[str] = set()
    train_scheme_counts: Counter[str] = Counter()
    test_scheme_counts: Counter[str] = Counter()

    for name in train_images:
        stem = Path(name).stem
        sequence = parse_sequence(stem)
        if sequence is None:
            train_scheme_counts["unparsed"] += 1
            continue
        train_scheme_counts[sequence["scheme"]] += 1
        train_by_group[sequence["group"]].append((sequence["frame"], stem))
        train_semantic_keys.add(sequence["semantic_key"])

    for name in test_images:
        stem = Path(name).stem
        sequence = parse_sequence(stem)
        if sequence is None:
            test_scheme_counts["unparsed"] += 1
            continue
        test_scheme_counts[sequence["scheme"]] += 1
        test_parsed.append((stem, sequence))

    shared_group = 0
    exact_semantic = 0
    nearest_distances: list[int] = []
    for _, sequence in test_parsed:
        neighbors = train_by_group.get(sequence["group"])
        if neighbors:
            shared_group += 1
            nearest_distances.append(
                min(abs(sequence["frame"] - frame) for frame, _ in neighbors)
            )
        if sequence["semantic_key"] in train_semantic_keys:
            exact_semantic += 1

    adjacent_pairs = 0
    both_empty = 0
    one_empty = 0
    both_positive = 0
    both_positive_shared_class = 0
    for members in train_by_group.values():
        by_frame: dict[int, list[str]] = defaultdict(list)
        for frame, stem in members:
            by_frame[frame].append(stem)
        frames = sorted(by_frame)
        for frame in frames:
            next_frame = frame + 1
            if next_frame not in by_frame:
                continue
            for left in by_frame[frame]:
                for right in by_frame[next_frame]:
                    adjacent_pairs += 1
                    left_classes = image_classes.get(left, set())
                    right_classes = image_classes.get(right, set())
                    if not left_classes and not right_classes:
                        both_empty += 1
                    elif not left_classes or not right_classes:
                        one_empty += 1
                    else:
                        both_positive += 1
                        if left_classes & right_classes:
                            both_positive_shared_class += 1

    return {
        "train_filename_schemes": dict(sorted(train_scheme_counts.items())),
        "test_filename_schemes": dict(sorted(test_scheme_counts.items())),
        "test_images_sharing_train_group": shared_group,
        "test_images_sharing_exact_semantic_key": exact_semantic,
        "nearest_train_frame_distance_for_shared_groups": distribution(nearest_distances),
        "shared_group_distance_le": {
            str(limit): sum(distance <= limit for distance in nearest_distances)
            for limit in (1, 2, 3)
        },
        "train_adjacent_frame_pairs": {
            "total": adjacent_pairs,
            "both_empty": both_empty,
            "one_empty": one_empty,
            "both_positive": both_positive,
            "both_positive_shared_class": both_positive_shared_class,
        },
    }


def main() -> None:
    args = parse_args()
    train_zip = args.train_zip.resolve()
    test_zip = choose_test_zip(train_zip, args.test_zip)
    test_zip = test_zip.resolve()
    for path in (train_zip, test_zip):
        if not path.is_file():
            raise FileNotFoundError(path)

    train_summary, image_classes = audit_train(train_zip)
    train_images, _ = archive_manifest(train_zip)
    test_images, test_xmls = archive_manifest(test_zip)
    sequence_summary = audit_sequences(train_images, test_images, image_classes)

    report = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train": train_summary,
        "test": {
            "archive": str(test_zip),
            "archive_bytes": test_zip.stat().st_size,
            "images": len(test_images),
            "xml_files": len(test_xmls),
        },
        "sequence_analysis": sequence_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {args.output}")
    print(
        json.dumps(
            {
                "train_images": train_summary["images"],
                "objects": train_summary["objects"],
                "test_images": len(test_images),
                "empty_images": train_summary["empty_images"],
                "out_of_bounds": len(train_summary["out_of_bounds"]),
                "shared_test_groups": sequence_summary[
                    "test_images_sharing_train_group"
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
