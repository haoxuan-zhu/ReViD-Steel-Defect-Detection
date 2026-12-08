"""Fuse synthetic predictions from multiple observations of the same defect."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from postprocess import export_rows, postprocess


def main():
    config = json.loads((ROOT / "configs/inference.json").read_text(encoding="utf-8"))
    # Each box is already in the original image coordinate system (x, y, w, h).
    views = [
        ("whole/I", [40, 24, 30, 20], 0.90),
        ("whole/H", [41, 24, 30, 20], 0.85),
        ("gamma1.4/I", [40, 25, 31, 20], 0.83),
        ("gamma1.4/V", [39, 24, 31, 21], 0.79),
    ]
    size = (160, 120)
    raw = [
        dict(image_id="example", category_id=1, view_id=view, bbox=box, score=score)
        for view, box, score in views
    ]
    fused = postprocess(raw, "example", size, config)
    print(json.dumps(export_rows(fused, "example.jpg", size, config["classes"]), indent=2))


if __name__ == "__main__":
    main()
