"""M6 - Skin image analysis.

* Photo quality gate (face found, sharp, well lit) -> "please retake".
* ITA (Individual Typology Angle) skin-tone estimate for the fairness audit.
* Vision Transformer fine-tuning (timm) for skin type: oily / dry / normal.
* Grad-CAM heatmap for explainability.

torch / timm / pytorch-grad-cam are imported lazily so the rest of SkinSense
works without a GPU stack installed.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

IMAGE_CLASSES = ["dry", "normal", "oily"]

# ----------------------------------------------------------------------------- quality gate

def _face_detector():
    """OpenCV Haar cascade (ships with opencv-python 4.x). Returns None if unavailable."""
    try:
        path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        det = cv2.CascadeClassifier(str(path))
        return None if det.empty() else det
    except Exception:
        return None


SHARP_SIDE = 512          # sharpness is measured at a fixed size: phone photos (12 MP) would otherwise look blurry


def _sharpness(gray: np.ndarray, side: int = SHARP_SIDE) -> float:
    """Variance of the Laplacian after resizing the longest side to SHARP_SIDE.

    Raw Laplacian variance falls with resolution (each pixel changes less), so a sharp 4000-px phone
    photo scored lower than a blurry webcam image. Normalising the size makes the score comparable."""
    h, w = gray.shape[:2]
    scale = side / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def quality_check(rgb: np.ndarray, min_blur: float = 12.0, soft_blur: float = 35.0, min_brightness: float = 60.0,
                  max_brightness: float = 215.0, max_overexposed: float = 0.08,
                  require_face: bool = True) -> dict:
    """rgb: HxWx3 uint8. Returns {ok, issues, notes, face_box, metrics}.

    issues block the analysis; notes are shown but the analysis still runs."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    over = float((gray > 250).mean())
    issues, notes = [], []
    if brightness < min_brightness:
        issues.append("Photo is too dark - use natural daylight.")
    if brightness > max_brightness or over > max_overexposed:
        issues.append("Photo is over-exposed - avoid flash and direct light.")
    face, det = None, _face_detector() if require_face else None
    if require_face and det is not None:
        h, w = gray.shape
        scale = min(1.0, 800 / max(h, w))                # detect on a smaller copy: faster, same result
        small = cv2.resize(gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else gray
        faces = det.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            issues.append("No face detected - take a front-facing photo without filters.")
        else:
            fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            face = tuple(int(round(v / scale)) for v in (fx, fy, fw, fh))
    # judge sharpness on the face itself: portrait-mode photos blur the background on purpose
    region = gray[face[1]:face[1] + face[3], face[0]:face[0] + face[2]] if face else gray
    blur = _sharpness(region, 256 if face else SHARP_SIDE)
    if blur < min_blur:
        issues.append("Photo looks blurry - hold the camera steady and tap the face to focus.")
    elif blur < soft_blur:
        notes.append("The photo is a little soft; a sharper one may give a better result.")
    return {"ok": not issues, "issues": issues, "notes": notes, "face_box": face,
            "metrics": {"blur": blur, "brightness": brightness, "overexposed": over}}


def crop_face(rgb: np.ndarray, box, margin: float = 0.15) -> np.ndarray:
    if box is None:
        return rgb
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = rgb.shape[:2]
    return rgb[max(0, y - my): min(H, y + h + my), max(0, x - mx): min(W, x + w + mx)]


# ----------------------------------------------------------------------------- ITA skin tone

ITA_BANDS = [(55, "very light"), (41, "light"), (28, "intermediate"), (10, "tan"),
             (-30, "brown"), (-np.inf, "dark")]


def skin_mask(rgb: np.ndarray) -> np.ndarray:
    ycrcb = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
    return cv2.inRange(ycrcb, (0, 133, 77), (255, 173, 127)) > 0


def ita(rgb: np.ndarray) -> dict:
    """Individual Typology Angle: ITA = arctan((L* - 50) / b*) in degrees."""
    from skimage.color import rgb2lab
    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    m = skin_mask(rgb)
    if m.sum() < 100:
        m = np.ones(rgb.shape[:2], bool)
    L, b = np.median(lab[..., 0][m]), np.median(lab[..., 2][m])
    angle = float(np.degrees(np.arctan2(L - 50, b)))
    band = next(name for thr, name in ITA_BANDS if angle > thr)
    return {"ita_deg": angle, "tone_group": band}


# ----------------------------------------------------------------------------- ViT model

def build_model(arch: str = "vit_small_patch16_224", n_classes: int = 3, pretrained: bool = True):
    import timm
    return timm.create_model(arch, pretrained=pretrained, num_classes=n_classes)


def transforms(train: bool):
    from torchvision import transforms as T
    norm = T.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    if train:
        return T.Compose([T.RandomResizedCrop(224, scale=(0.7, 1.0)), T.RandomHorizontalFlip(),
                          T.ColorJitter(0.3, 0.3, 0.2, 0.02), T.RandomRotation(10),
                          T.ToTensor(), norm])
    return T.Compose([T.Resize(256), T.CenterCrop(224), T.ToTensor(), norm])


def train_vit(data_dir: str, out_path: str = "models/vit_skin.pt",
              arch: str = "vit_small_patch16_224", epochs: int = 8, batch_size: int = 32,
              lr: float = 3e-5, seed: int = 42) -> dict:
    """data_dir: ImageFolder layout with train/ and valid/ (or test/) subfolders,
    each containing dry/ normal/ oily/."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from torchvision.datasets import ImageFolder

    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    root = Path(data_dir)
    val_dir = next((root / d for d in ["valid", "val", "test"] if (root / d).exists()), None)
    tr_ds = ImageFolder(root / "train", transforms(True))
    va_ds = ImageFolder(val_dir, transforms(False))
    tr = DataLoader(tr_ds, batch_size, shuffle=True, num_workers=2)
    va = DataLoader(va_ds, batch_size, num_workers=2)

    model = build_model(arch, len(tr_ds.classes)).to(dev)
    counts = np.bincount(tr_ds.targets, minlength=len(tr_ds.classes))
    w = torch.tensor(counts.sum() / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w.to(dev), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(tr))
    scaler = torch.amp.GradScaler(enabled=dev == "cuda")

    best, history = 0.0, []
    for ep in range(epochs):
        model.train()
        for x, y in tr:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            with torch.autocast(dev, enabled=dev == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
        acc = evaluate_vit(model, va, dev)["accuracy"]
        history.append({"epoch": ep + 1, "val_accuracy": acc})
        print(f"epoch {ep + 1}/{epochs}  val_acc={acc:.3f}")
        if acc > best:
            best = acc
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arch": arch,
                        "classes": tr_ds.classes}, out_path)
    return {"best_val_accuracy": best, "history": history, "classes": tr_ds.classes}


def evaluate_vit(model, loader, dev: str) -> dict:
    import torch
    from sklearn.metrics import confusion_matrix, f1_score
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            ps.append(model(x.to(dev)).argmax(1).cpu().numpy()); ys.append(y.numpy())
    y, p = np.concatenate(ys), np.concatenate(ps)
    return {"accuracy": float((y == p).mean()), "macro_f1": float(f1_score(y, p, average="macro")),
            "confusion_matrix": confusion_matrix(y, p).tolist()}


class SkinTypeClassifier:
    def __init__(self, ckpt_path: str = "models/vit_skin.pt"):
        import torch
        ck = torch.load(ckpt_path, map_location="cpu")
        self.classes = ck["classes"]
        self.model = build_model(ck["arch"], len(self.classes), pretrained=False)
        self.model.load_state_dict(ck["state_dict"]); self.model.eval()
        self.tf = transforms(False)

    def predict(self, rgb: np.ndarray) -> dict:
        import torch
        from PIL import Image
        x = self.tf(Image.fromarray(rgb)).unsqueeze(0)
        with torch.no_grad():
            prob = torch.softmax(self.model(x), 1)[0].numpy()
        i = int(prob.argmax())
        return {"skin_type": self.classes[i], "confidence": float(prob[i]),
                "probabilities": dict(zip(self.classes, map(float, prob)))}

    def gradcam(self, rgb: np.ndarray) -> np.ndarray:
        """Return an RGB heatmap overlay (ViT-aware reshape)."""
        from PIL import Image
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image

        def reshape(t, h=14, w=14):
            r = t[:, -h * w:, :].reshape(t.size(0), h, w, t.size(2))
            return r.permute(0, 3, 1, 2)

        x = self.tf(Image.fromarray(rgb)).unsqueeze(0)
        cam = GradCAM(model=self.model, target_layers=[self.model.blocks[-1].norm1],
                      reshape_transform=reshape)
        g = cam(input_tensor=x)[0]
        img = np.asarray(Image.fromarray(rgb).resize((256, 256)).crop((16, 16, 240, 240))) / 255.0
        return show_cam_on_image(img.astype(np.float32), g, use_rgb=True)


# ----------------------------------------------------------------------------- heuristic demo analyser

def heuristic_analysis(rgb: np.ndarray) -> dict:
    """Training-free skin analysis used in DEMO mode (before the ViT is trained).
    Shine  = share of specular highlight pixels (high value, low saturation) on skin.
    Texture = local high-frequency energy (flakiness / roughness proxy).
    Redness = mean CIELAB a* on skin.
    Returns indicative scores and a skin-type guess, plus a heatmap of detected shine."""
    from skimage.color import rgb2lab
    img = cv2.resize(rgb, (256, 256))
    # fill the largest skin region's convex hull, so bright highlights *inside* the face
    # (which are not skin-coloured) are counted
    m0 = skin_mask(img).astype(np.uint8)
    cnts, _ = cv2.findContours(m0, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m = np.zeros_like(m0)
    if cnts:
        cv2.fillPoly(m, [cv2.convexHull(max(cnts, key=cv2.contourArea))], 1)
    m = m > 0
    if m.sum() < 500:
        m = np.ones(img.shape[:2], bool)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    v, sat = hsv[..., 2].astype(float), hsv[..., 1].astype(float)
    v_thr = np.percentile(v[m], 92)
    shine_mask = (v >= max(v_thr, 200)) & (sat < 70) & m
    shine = float(shine_mask.sum() / m.sum())
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(float)
    hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 3))
    texture = float(hp[m].mean())
    a_star = float(np.median(rgb2lab(img / 255.0)[..., 1][m]))
    shine_s = float(np.clip(shine / 0.06, 0, 1))
    texture_s = float(np.clip((texture - 2) / 8, 0, 1))
    red_s = float(np.clip((a_star - 8) / 17, 0, 1))
    if shine_s > 0.55:
        guess = "oily"
    elif texture_s > 0.55 and shine_s < 0.25:
        guess = "dry"
    elif shine_s > 0.3:
        guess = "combination"
    else:
        guess = "normal"
    heat = cv2.GaussianBlur(shine_mask.astype(np.float32), (0, 0), 6)
    heat = heat / heat.max() if heat.max() > 0 else heat
    overlay = (0.6 * img + 0.4 * cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]).astype(np.uint8)
    return {"skin_type": guess, "scores": {"shine": round(shine_s * 100), "texture": round(texture_s * 100),
                                           "redness": round(red_s * 100)},
            "overlay": overlay, "method": "heuristic (demo) - train the ViT for real predictions"}


# ----------------------------------------------------------------------------- visible concerns

# Face regions as fractions of the detected face box (x0, x1, y0, y1). Eyes, brows, nostrils and lips are
# left out so they are not mistaken for spots.
REGIONS = {
    "forehead": (0.25, 0.75, 0.03, 0.20),
    "left cheek": (0.10, 0.36, 0.50, 0.78),
    "right cheek": (0.64, 0.90, 0.50, 0.78),
    "nose": (0.43, 0.57, 0.42, 0.62),
    "chin": (0.36, 0.64, 0.90, 1.00),
}
UNDER_EYE = [(0.20, 0.40, 0.46, 0.54), (0.60, 0.80, 0.46, 0.54)]
LEVELS = ["none", "mild", "moderate", "noticeable"]
CONCERN_INFO = {   # key -> (label, Get started concern it maps to, product type hint)
    "acne": ("Breakouts / acne", "Breakouts & acne", None),
    "redness": ("Redness", "Redness & sensitivity", None),
    "dark_spots": ("Dark spots / pigmentation", "Dullness & dark spots", None),
    "uneven_tone": ("Uneven skin tone", "Dullness & dark spots", None),
    "shine": ("Oiliness / shine", "Oiliness & shine", None),
    "dark_circles": ("Dark circles", None, "Eye cream"),
    # extra concerns the trained model (concern_model.py) can recognise
    "dry": ("Dry patches", "Dryness & tightness", None),
    "oily": ("Oiliness / shine", "Oiliness & shine", None),
    "pores": ("Enlarged pores", "Oiliness & shine", None),
    "wrinkles": ("Fine lines / wrinkles", "Fine lines & ageing", None),
    "eye_bags": ("Eye bags / puffiness", None, "Eye cream"),
}
MODEL_LEVELS = ["none", "possible", "likely", "very likely"]


def concerns_from_model(probs: dict, heuristic: dict | None = None) -> dict:
    """Turn the trained model's per-concern probabilities into the same structure as concern_analysis()."""
    out = []
    for key, v in probs.items():
        p, thr = v["probability"], v["threshold"]
        rank = 0 if p < thr else 1 + min(2, int(3 * (p - thr) / max(1 - thr, 1e-6)))
        label, concern, ptype = CONCERN_INFO.get(key, (key.replace("_", " ").title(), None, None))
        out.append({"key": key, "label": label, "level": MODEL_LEVELS[rank], "rank": rank, "value": round(p, 3),
                    "detail": f"model confidence {p:.0%}", "concern": concern, "product_type": ptype})
    out.sort(key=lambda c: (-c["rank"], -c["value"]))
    top = next((c for c in out if c["rank"] > 0 and c["concern"]), None)
    res = {"concerns": out, "top_concern": top["concern"] if top else None, "method": "trained model",
           "overlay": None, "n_acne": 0, "n_dark_spots": 0}
    if heuristic:                       # keep the circles only where the model agrees
        keep = {c["key"] for c in out if c["rank"] > 0}
        if {"acne", "dark_spots"} & keep:
            res.update(overlay=heuristic.get("overlay"),
                       n_acne=heuristic.get("n_acne", 0) if "acne" in keep else 0,
                       n_dark_spots=heuristic.get("n_dark_spots", 0) if "dark_spots" in keep else 0)
    return res
SIDE = 320


def _level(value: float, cuts: tuple) -> int:
    return int(sum(value >= c for c in cuts))


def _box(shape, frac):
    h, w = shape[:2]
    x0, x1, y0, y1 = frac
    return int(x0 * w), int(x1 * w), int(y0 * h), int(y1 * h)


def _spots(score_map: np.ndarray, mask: np.ndarray, thr: float, min_px: int, max_px: int):
    """Connected blobs where score_map > thr inside mask, with a plausible size for a spot."""
    blobs = ((score_map > thr) & mask).astype(np.uint8)
    n, _, stats, cents = cv2.connectedComponentsWithStats(blobs, 8)
    keep = [(int(cents[i][0]), int(cents[i][1]), int(stats[i, cv2.CC_STAT_AREA])) for i in range(1, n)
            if min_px <= stats[i, cv2.CC_STAT_AREA] <= max_px]
    return keep


def concern_analysis(face_rgb: np.ndarray) -> dict:
    """Training-free screening of visible concerns on the face box (no margin).

    Works in CIELAB at a fixed size and compares each pixel with its own neighbourhood, so it adapts to
    every skin tone instead of using absolute colour thresholds:
      acne / blemishes  = small blobs much redder (a*) than the surrounding skin
      dark spots        = small blobs darker (L*) than the surrounding skin and not red
      redness           = share of cheek/forehead skin clearly redder than the face's median
      uneven tone       = spread of smoothed lightness across the skin regions
      dark circles      = under-eye lightness vs cheek lightness
      shine             = specular highlights (bright, unsaturated) on the T-zone
    Indicative only: lighting, makeup and filters change all of these. Not a diagnosis."""
    img = cv2.resize(face_rgb, (SIDE, SIDE), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(img.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    L, a = lab[..., 0], lab[..., 1]
    # close small holes: red bumps and dark spots are often not "skin-coloured" themselves
    skin = cv2.morphologyEx(skin_mask(img).astype(np.uint8), cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))) > 0
    region = np.zeros(skin.shape, bool)
    for frac in REGIONS.values():
        x0, x1, y0, y1 = _box(img.shape, frac)
        region[y0:y1, x0:x1] = True
    m = region & skin
    if m.sum() < 0.03 * SIDE * SIDE:            # skin colour not detected (unusual light): use the regions
        m = region
    area = float(m.sum())
    a_hp = a - cv2.GaussianBlur(a, (0, 0), 8)
    L_hp = cv2.GaussianBlur(L, (0, 0), 10) - L
    min_px, max_px = 6, int(0.004 * SIDE * SIDE)

    acne = _spots(a_hp, m, 5.0, min_px, max_px)
    L_med = float(np.median(L[m]))
    dark = _spots(L_hp * (a_hp < 3), m, float(np.clip(0.11 * L_med, 3.0, 7.0)), min_px, max_px)  # relative to tone
    a_s = cv2.GaussianBlur(a, (0, 0), 3)
    red_frac = float(((a_s - np.median(a[m])) > 7)[m].mean())
    L_s = cv2.GaussianBlur(L, (0, 0), 6)
    tone_sd = float(np.std(L_s[m]))
    cheeks = np.zeros_like(m)
    for k in ("left cheek", "right cheek"):
        x0, x1, y0, y1 = _box(img.shape, REGIONS[k])
        cheeks[y0:y1, x0:x1] = True
    eyes = np.zeros_like(m)
    for frac in UNDER_EYE:
        x0, x1, y0, y1 = _box(img.shape, frac)
        eyes[y0:y1, x0:x1] = True
    cheek_L = float(np.median(L[cheeks & (skin | ~skin.any())]))
    circles = 100.0 * (cheek_L - float(np.median(L[eyes]))) / max(cheek_L, 1.0)   # % darker than the cheeks
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    tz = np.zeros_like(m)
    for k in ("forehead", "nose"):
        x0, x1, y0, y1 = _box(img.shape, REGIONS[k])
        tz[y0:y1, x0:x1] = True
    shine = float(((hsv[..., 2] > 215) & (hsv[..., 1] < 60))[tz].mean())

    per_1000 = 1000.0 / max(area, 1.0)
    found = {
        "acne": (_level(len(acne), (3, 8, 15)), len(acne), f"{len(acne)} small red bump(s) found"),
        "dark_spots": (_level(len(dark), (3, 7, 14)), len(dark), f"{len(dark)} darker spot(s) found"),
        "redness": (_level(red_frac, (0.06, 0.14, 0.25)), round(red_frac * 100, 1),
                    f"{red_frac:.0%} of cheek and forehead skin looks red"),
        "uneven_tone": (_level(tone_sd, (4.5, 6.5, 9.0)), round(tone_sd, 1), "lightness varies across the face"),
        "dark_circles": (_level(circles, (7, 12, 18)), round(circles, 1),
                         f"under-eye area is {max(circles, 0):.0f}% darker than the cheeks"),
        "shine": (_level(shine, (0.03, 0.08, 0.15)), round(shine * 100, 1), f"{shine:.0%} of the T-zone is shiny"),
    }
    concerns = []
    for key, (lvl, value, detail) in found.items():
        label, concern, ptype = CONCERN_INFO[key]
        concerns.append({"key": key, "label": label, "level": LEVELS[lvl], "rank": lvl, "value": value,
                         "detail": detail, "concern": concern, "product_type": ptype})
    concerns.sort(key=lambda c: -c["rank"])
    overlay = img.copy()
    for x, y, px in acne:
        cv2.circle(overlay, (x, y), max(5, int(np.sqrt(px)) + 3), (255, 92, 92), 2)
    for x, y, px in dark:
        cv2.circle(overlay, (x, y), max(5, int(np.sqrt(px)) + 3), (124, 58, 237), 2)
    top = next((c for c in concerns if c["rank"] > 0 and c["concern"]), None)
    return {"concerns": concerns, "top_concern": top["concern"] if top else None, "overlay": overlay,
            "n_acne": len(acne), "n_dark_spots": len(dark), "density_per_1000px": round(len(acne) * per_1000, 2)}


def analyze(rgb: np.ndarray, classifier: SkinTypeClassifier | None, concern_model=None) -> dict:
    q = quality_check(rgb)
    out = {"quality": q}
    if not q["ok"]:
        return out
    face = crop_face(rgb, q["face_box"])
    out["tone"] = ita(face)
    box = q["face_box"]
    try:
        heur = concern_analysis(rgb[box[1]:box[1] + box[3], box[0]:box[0] + box[2]] if box else rgb)
        heur["method"] = "image measurements"
        out["concerns"] = concerns_from_model(concern_model.predict(face), heur) if concern_model else heur
    except Exception as ex:          # never let the optional screening break the skin-type result
        out["concerns"] = {"concerns": [], "top_concern": None, "overlay": None, "error": str(ex)}
    if classifier is not None:
        out["prediction"] = classifier.predict(face)
    else:
        out["heuristic"] = heuristic_analysis(face)
    return out
