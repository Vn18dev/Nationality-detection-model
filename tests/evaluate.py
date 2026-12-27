"""Evaluate emotion accuracy on FER2013 and age error on UTKFace samples.

Runs the local pipeline on small dataset samples and prints results.
Models must already be trained and saved to models/.
"""

import sys
from pathlib import Path

import numpy as np

# Ensure the project root (parent of tests/) is importable when run as a script.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline import analyze_image, load_image_from_bytes

DATASETS = Path("datasets")
FER_TEST = DATASETS / "fer2013" / "test"
UTKFACE = DATASETS / "utkface" / "UTKFace"

RANDOM_SEED = 42
FER_PER_CLASS = 10
UTK_SAMPLE = 40


def _list_fer_images():
    images = []
    import random

    random.seed(RANDOM_SEED)
    if not FER_TEST.exists():
        return images
    for cls_dir in sorted(FER_TEST.iterdir()):
        if not cls_dir.is_dir():
            continue
        files = [
            p for p in cls_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        ]
        files = random.sample(files, min(len(files), FER_PER_CLASS))
        for p in files:
            images.append((p, cls_dir.name.lower()))
    return images


def _list_utk_images():
    images = []
    import random

    random.seed(RANDOM_SEED)
    if not UTKFACE.exists():
        return images
    files = [
        p for p in UTKFACE.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    files = random.sample(files, min(len(files), UTK_SAMPLE))
    for p in files:
        try:
            true_age = int(p.name.split("_")[0])
        except (ValueError, IndexError):
            continue
        images.append((p, true_age))
    return images


def main():
    fer = _list_fer_images()
    utk = _list_utk_images()

    fer_correct = 0
    fer_total = 0
    for path, true_label in fer:
        try:
            res = analyze_image(load_image_from_bytes(path.read_bytes()))
        except Exception as exc:
            print(f"FER {path.name}: skipped ({exc})")
            continue
        if res.get("error") or res["emotion"] is None:
            continue
        fer_total += 1
        if res["emotion"] == true_label:
            fer_correct += 1
    fer_acc = fer_correct / fer_total if fer_total else 0.0
    print(f"FER2013 emotion accuracy: {fer_correct}/{fer_total} = {fer_acc:.3f}")

    utk_errors = []
    for path, true_age in utk:
        try:
            res = analyze_image(load_image_from_bytes(path.read_bytes()))
        except Exception as exc:
            print(f"UTK {path.name}: skipped ({exc})")
            continue
        if res.get("error") or res["age"] is None:
            continue
        # Map predicted bin to midpoint for error calculation
        bin_midpoints = {"0-2": 1, "3-9": 6, "10-19": 14, "20-39": 29, "40+": 45}
        pred_age = bin_midpoints.get(res["age"], 0)
        utk_errors.append(abs(pred_age - true_age))

    if utk_errors:
        mae = float(np.mean(utk_errors))
        print(
            f"UTKFace age MAE: {mae:.2f} years over {len(utk_errors)} images "
            f"(max {max(utk_errors)}, min {min(utk_errors)})"
        )
    else:
        print("UTKFace: no valid predictions")

    print("\nDone. Results are estimates from small samples; do not fail on small differences.")


if __name__ == "__main__":
    main()
