"""Trained face-concern model: acne, dark spots, dryness, enlarged pores, eye bags, oiliness, redness, wrinkles.

Data: Roboflow Universe "Face Skin Problems" (dental-caries-mlx7r/face-skin-problems-acnes-collapse),
exported from Roboflow in any of these formats (all are read):
  * COCO JSON                   train/_annotations.coco.json + images
  * YOLO (v5/v8/v11)            train/images/*.jpg + train/labels/*.txt + data.yaml
  * Multi-label classification  train/_classes.csv (filename + one 0/1 column per class)

The boxes are turned into image-level labels ("this photo shows acne and redness") and a pretrained CNN
is fine-tuned for multi-label classification (one sigmoid per concern). Per-concern thresholds are tuned
on the validation split for F1; AUROC / F1 per concern on the test split go to reports/concern_model.json.

    pip install torch torchvision timm
    python run.py train-concerns --data-dir data/raw_face/face-skin-problems --epochs 12

GPU recommended (Colab T4: ~15 min). On a laptop CPU use --arch mobilenetv3_large_100 --epochs 6.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import config as C

MODEL_PATH = C.MODELS / "concern_model.pt"
REPORT_PATH = C.ROOT / "reports" / "concern_model.json"
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Roboflow class names -> SkinSense concern keys
CLASS_KEYS = [
    (r"acne|pimple|zit|blemish|blackhead|whitehead", "acne"),
    (r"dark.?spot|spot|pigment|melasma|tan", "dark_spots"),
    (r"dry", "dry"),
    (r"pore", "pores"),
    (r"eye.?bag|bags|puff|dark.?circle", "eye_bags"),
    (r"oil", "oily"),
    (r"red|rosacea", "redness"),
    (r"wrinkle|fine.?line|aging|ageing", "wrinkles"),
]


def concern_key(name: str) -> str | None:
    n = str(name).lower()
    for rx, key in CLASS_KEYS:
        if re.search(rx, n):
            return key
    return None


# ----------------------------------------------------------------------------- reading Roboflow exports

def _split_dirs(root: Path) -> dict:
    out = {}
    for name, alias in (("train", ("train",)), ("valid", ("valid", "val", "validation")), ("test", ("test",))):
        d = next((root / a for a in alias if (root / a).is_dir()), None)
        if d is not None:
            out[name] = d
    if not out:
        raise FileNotFoundError(f"No train/ valid/ test/ folders in {root}. Unzip the Roboflow export there.")
    return out


def _read_coco(d: Path) -> tuple[list, list] | None:
    f = d / "_annotations.coco.json"
    if not f.exists():
        js = list(d.glob("*.json"))
        if not js:
            return None
        f = js[0]
    js = json.loads(f.read_text(encoding="utf-8"))
    cats = {c["id"]: c["name"] for c in js.get("categories", [])}
    labels = {im["id"]: set() for im in js.get("images", [])}
    for a in js.get("annotations", []):
        if a.get("image_id") in labels and a.get("category_id") in cats:
            labels[a["image_id"]].add(cats[a["category_id"]])
    files = {im["id"]: d / im["file_name"] for im in js.get("images", [])}
    return [(files[i], labels[i]) for i in files], sorted(set(cats.values()))


def _read_yolo(d: Path, names: list[str]) -> tuple[list, list] | None:
    img_dir, lab_dir = d / "images", d / "labels"
    if not img_dir.is_dir():
        return None
    items = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT):
        lab = lab_dir / (img.stem + ".txt")
        idx = set()
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if parts and parts[0].isdigit() and int(parts[0]) < len(names):
                    idx.add(names[int(parts[0])])
        items.append((img, idx))
    return items, list(names)


def _read_csv(d: Path) -> tuple[list, list] | None:
    f = d / "_classes.csv"
    if not f.exists():
        return None
    import pandas as pd
    df = pd.read_csv(f)
    df.columns = [str(c).strip() for c in df.columns]
    fcol = df.columns[0]
    classes = [c for c in df.columns[1:]]
    items = [(d / str(r[fcol]), {c for c in classes if int(r[c]) == 1}) for _, r in df.iterrows()]
    return items, classes


def _yolo_names(root: Path) -> list[str]:
    for y in [root / "data.yaml", *root.glob("*.yaml")]:
        if y.exists():
            txt = y.read_text(encoding="utf-8")
            m = re.search(r"names:\s*\[(.*?)\]", txt, re.S)
            if m:
                return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
            m = re.search(r"names:\s*\n((?:\s+(?:-|\d+:).*\n?)+)", txt)
            if m:
                return [re.sub(r"^\s*(-|\d+:)\s*", "", l).strip().strip("'\"") for l in m.group(1).splitlines() if l.strip()]
    return []


def load_dataset(root: str | Path) -> tuple[dict, list[str]]:
    """{'train': [(path, {keys})...], 'valid': [...], 'test': [...]}, concern keys (sorted)."""
    root = Path(root)
    names = _yolo_names(root)
    splits, raw_classes = {}, set()
    for split, d in _split_dirs(root).items():
        got = _read_coco(d) or _read_csv(d) or (_read_yolo(d, names) if names else None)
        if got is None:
            raise ValueError(f"Could not read labels in {d}: export from Roboflow as COCO JSON, YOLO or "
                             "Multi-Label Classification CSV")
        items, classes = got
        raw_classes |= set(classes)
        splits[split] = [(p, {k for k in map(concern_key, labs) if k}) for p, labs in items if p.exists()]
    keys = sorted({concern_key(c) for c in raw_classes} - {None})
    if not keys:
        raise ValueError(f"None of the classes {sorted(raw_classes)} look like skin concerns")
    if "valid" not in splits:                       # carve a validation split out of train
        tr = splits["train"]
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(tr))
        cut = max(1, len(tr) // 6)
        splits["valid"] = [tr[i] for i in idx[:cut]]
        splits["train"] = [tr[i] for i in idx[cut:]]
    return splits, keys


def label_matrix(items: list, keys: list[str]) -> np.ndarray:
    return np.array([[k in labs for k in keys] for _, labs in items], dtype=np.float32)


def summary(splits: dict, keys: list[str]) -> dict:
    return {s: {"images": len(v), **{k: int(label_matrix(v, keys)[:, i].sum()) for i, k in enumerate(keys)}}
            for s, v in splits.items()}


# ----------------------------------------------------------------------------- training

def best_thresholds(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-concern threshold that maximises F1 on the validation split."""
    from sklearn.metrics import f1_score
    out = []
    for j in range(y.shape[1]):
        grid = np.linspace(0.1, 0.9, 17)
        f1 = [f1_score(y[:, j], p[:, j] >= t, zero_division=0) for t in grid]
        out.append(float(grid[int(np.argmax(f1))]) if y[:, j].any() else 0.5)
    return np.array(out, dtype=np.float32)


def metrics(y: np.ndarray, p: np.ndarray, thr: np.ndarray, keys: list[str]) -> dict:
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    per = {}
    for j, k in enumerate(keys):
        yj, pj = y[:, j], p[:, j]
        hit = pj >= thr[j]
        per[k] = {"positives": int(yj.sum()),
                  "auroc": round(float(roc_auc_score(yj, pj)), 3) if 0 < yj.sum() < len(yj) else None,
                  "f1": round(float(f1_score(yj, hit, zero_division=0)), 3),
                  "precision": round(float(precision_score(yj, hit, zero_division=0)), 3),
                  "recall": round(float(recall_score(yj, hit, zero_division=0)), 3),
                  "threshold": round(float(thr[j]), 2)}
    aurocs = [v["auroc"] for v in per.values() if v["auroc"] is not None]
    return {"per_concern": per, "macro_auroc": round(float(np.mean(aurocs)), 3) if aurocs else None,
            "macro_f1": round(float(np.mean([v["f1"] for v in per.values()])), 3)}


def train(data_dir: str, out_path: str | Path = MODEL_PATH, arch: str = "efficientnet_b0", epochs: int = 12,
          batch_size: int = 32, lr: float = 3e-4, size: int = 288, seed: int = 42, workers: int = 2) -> dict:
    import torch
    from PIL import Image
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from torchvision import transforms as T
    import timm

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    splits, keys = load_dataset(data_dir)
    print("Concerns:", keys)
    for s, v in summary(splits, keys).items():
        print(f"  {s}: {v}")
    norm = T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    tf_tr = T.Compose([T.RandomResizedCrop(size, scale=(0.6, 1.0)), T.RandomHorizontalFlip(),
                       T.ColorJitter(0.25, 0.25, 0.15, 0.02), T.RandomRotation(10), T.ToTensor(), norm])
    tf_ev = T.Compose([T.Resize(int(size * 1.1)), T.CenterCrop(size), T.ToTensor(), norm])

    class DS(Dataset):
        def __init__(self, items, tf):
            self.items, self.tf, self.y = items, tf, label_matrix(items, keys)

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.tf(Image.open(self.items[i][0]).convert("RGB")), torch.from_numpy(self.y[i])

    tr = DataLoader(DS(splits["train"], tf_tr), batch_size, shuffle=True, num_workers=workers, drop_last=True)
    va = DataLoader(DS(splits["valid"], tf_ev), batch_size, num_workers=workers)
    te = DataLoader(DS(splits["test"], tf_ev), batch_size, num_workers=workers) if splits.get("test") else None

    model = timm.create_model(arch, pretrained=True, num_classes=len(keys)).to(dev)
    y_tr = label_matrix(splits["train"], keys)
    pos = y_tr.sum(0)
    pos_weight = torch.tensor(np.clip((len(y_tr) - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float32).to(dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.02)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(len(tr), 1), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    def predict(loader):
        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for x, y in loader:
                ps.append(torch.sigmoid(model(x.to(dev))).float().cpu().numpy()); ys.append(y.numpy())
        return np.concatenate(ys), np.concatenate(ps)

    best, history = -1.0, []
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        yv, pv = predict(va)
        thr = best_thresholds(yv, pv)
        m = metrics(yv, pv, thr, keys)
        score = m["macro_auroc"] if m["macro_auroc"] is not None else m["macro_f1"]
        history.append({"epoch": ep + 1, "val_macro_auroc": m["macro_auroc"], "val_macro_f1": m["macro_f1"]})
        print(f"epoch {ep + 1}/{epochs}  val macro AUROC={m['macro_auroc']}  macro F1={m['macro_f1']}")
        if score > best:
            best = score
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arch": arch, "keys": keys, "size": size,
                        "thresholds": thr.tolist(), "val": m}, out_path)
    ck = torch.load(out_path, map_location=dev)
    model.load_state_dict(ck["state_dict"])
    result = {"arch": arch, "keys": keys, "data": summary(splits, keys), "history": history, "val": ck["val"]}
    if te is not None:
        yt, pt = predict(te)
        result["test"] = metrics(yt, pt, np.array(ck["thresholds"]), keys)
        print("Test:", json.dumps(result["test"], indent=1))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(result, indent=1))
    print(f"Saved model -> {out_path}\nSaved metrics -> {REPORT_PATH}")
    return result


# ----------------------------------------------------------------------------- using the model in the app

class ConcernClassifier:
    def __init__(self, path: str | Path = MODEL_PATH):
        import torch
        import timm
        from torchvision import transforms as T
        ck = torch.load(path, map_location="cpu")
        self.keys, self.thr, self.size = ck["keys"], np.array(ck["thresholds"]), ck.get("size", 288)
        self.val = ck.get("val", {})
        self.model = timm.create_model(ck["arch"], pretrained=False, num_classes=len(self.keys))
        self.model.load_state_dict(ck["state_dict"]); self.model.eval()
        self.tf = T.Compose([T.Resize(int(self.size * 1.1)), T.CenterCrop(self.size), T.ToTensor(),
                             T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def predict(self, rgb: np.ndarray) -> dict:
        import torch
        from PIL import Image
        with torch.no_grad():
            p = torch.sigmoid(self.model(self.tf(Image.fromarray(rgb)).unsqueeze(0)))[0].numpy()
        return {k: {"probability": float(p[i]), "threshold": float(self.thr[i])} for i, k in enumerate(self.keys)}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Train the face-concern model on a Roboflow export")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--arch", default="efficientnet_b0")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=288)
    # Windows cannot hand the image loader to worker processes, so it loads images in the main process
    ap.add_argument("--workers", type=int, default=0 if __import__("os").name == "nt" else 2)
    ap.add_argument("--check", action="store_true", help="only read the dataset and print the label counts")
    a = ap.parse_args(argv)
    if a.check:
        splits, keys = load_dataset(a.data_dir)
        print("Concerns:", keys)
        for s, v in summary(splits, keys).items():
            print(f"  {s}: {v}")
        return
    train(a.data_dir, MODEL_PATH, a.arch, a.epochs, a.batch_size, a.lr, a.size, workers=a.workers)


if __name__ == "__main__":
    main()
