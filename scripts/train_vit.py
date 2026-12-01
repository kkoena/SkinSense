"""Fine-tune the ViT skin-type classifier (M6).

Dataset: Kaggle "Oily, Dry and Normal Skin Types Dataset" (ImageFolder layout:
train/ valid/ test/ each with dry/ normal/ oily/).

    python scripts/train_vit.py --data-dir data/skin_images --epochs 8

Needs a GPU (free Colab T4 is enough: ~30-45 min).
Also writes reports/vit_results.json and, if the test split exists,
per-skin-tone accuracy using ITA estimates (reports/vit_fairness_ita.csv).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from skinsense import config as C                     # noqa: E402
from skinsense import skin_image as SI                 # noqa: E402
from skinsense.fairness import accuracy_by_group       # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--arch", default="vit_small_patch16_224")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--out", default=str(C.MODELS / "vit_skin.pt"))
    a = ap.parse_args()

    res = SI.train_vit(a.data_dir, a.out, a.arch, a.epochs, a.batch_size)
    C.REPORTS.mkdir(exist_ok=True, parents=True)

    test_dir = Path(a.data_dir) / "test"
    if test_dir.exists():
        from PIL import Image
        clf = SI.SkinTypeClassifier(a.out)
        y, yhat, tones, quality_fail = [], [], [], 0
        for cls_dir in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            for f in cls_dir.iterdir():
                if f.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                rgb = np.array(Image.open(f).convert("RGB"))
                q = SI.quality_check(rgb, require_face=False)
                quality_fail += int(not q["ok"])
                y.append(cls_dir.name); yhat.append(clf.predict(rgb)["skin_type"])
                tones.append(SI.ita(rgb)["tone_group"])
        y, yhat = np.array(y), np.array(yhat)
        res["test_accuracy"] = float((y == yhat).mean())
        res["test_quality_gate_fail_rate"] = quality_fail / max(len(y), 1)
        accuracy_by_group(y, yhat, tones).to_csv(C.REPORTS / "vit_fairness_ita.csv", index=False)
    (C.REPORTS / "vit_results.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
