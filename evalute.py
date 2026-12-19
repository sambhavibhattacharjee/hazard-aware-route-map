"""
Evaluate the pothole model on the RDD2022 India dataset (real Indian roads, phone cameras in vehicles).

What it does
  1. Reads the dataset's labels (Pascal VOC .xml files). Class D40 = pothole.
  2. Picks a balanced sample: half the images contain potholes, half don't (fixed seed, so it is repeatable).
  3. Runs YOUR Roboflow model on each image (each image = 1 Roboflow call; results are cached,
     so running the script again costs nothing).
  4. Compares the model's boxes with the labelled potholes and reports:
       - box level:   precision, recall, F1 (a detection counts if it overlaps a labelled pothole, IoU >= 0.3)
       - image level: "does this photo contain a pothole?" accuracy + confusion matrix
       - the same numbers at several confidence thresholds (to pick the best one)
       - day vs dark photos
  5. Optional --night-test: darkens daytime photos to simulate night, then compares the model
     on the dark photos with and without the app's night enhancement.

Usage (from the project folder)
  python evaluate.py --data datasets/RDD2022_India --limit 20          # quick check
  python evaluate.py --data datasets/RDD2022_India --limit 200         # the real run
  python evaluate.py --data datasets/RDD2022_India --limit 60 --night-test

Outputs go to the folder  evaluation/ :
  per_image.csv, metrics.json, thresholds.csv, confusion_matrix.png, examples/ (pictures with boxes)
  Works with the original RDD2022 download or a Roboflow Universe copy exported as "Pascal VOC".
"""
import argparse
import csv
import glob
import json
import os
import random
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image, ImageDraw

from detector import detect_road_hazards

# RDD2022 calls potholes "D40"; Roboflow copies of the dataset often rename it to "pothole"
POTHOLE_LABELS = {"d40", "pothole", "potholes", "pot-hole", "pot_hole"}
IOU_MATCH = 0.3          # potholes have fuzzy edges, so a looser overlap than the usual 0.5
DARK_BRIGHTNESS = 70     # average brightness (0-255) below this = "dark" photo
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
OUT_DIR = "evaluation"


# ---------------------------------------------------------------- dataset

def class_counts(root: str) -> "Counter":
    """How many boxes of each class name the dataset has (to check what potholes are called)."""
    from collections import Counter
    counts = Counter()
    for xml_path in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True):
        try:
            for obj in ET.parse(xml_path).getroot().findall("object"):
                counts[(obj.findtext("name") or "").strip()] += 1
        except ET.ParseError:
            pass
    return counts


def load_dataset(root: str) -> list[dict]:
    """Finds every labelled image under root (any folder layout) and its pothole boxes."""
    images = {}
    for path in glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True):
        images.setdefault(os.path.splitext(os.path.basename(path))[0], path)

    items = []
    for xml_path in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True):
        stem = os.path.splitext(os.path.basename(xml_path))[0]
        if stem not in images:
            continue
        try:
            tree = ET.parse(xml_path).getroot()
        except ET.ParseError:
            continue
        boxes = []
        for obj in tree.findall("object"):
            if (obj.findtext("name") or "").strip().lower() not in POTHOLE_LABELS:
                continue
            bb = obj.find("bndbox")
            if bb is None:
                continue
            boxes.append(tuple(float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")))
        size = tree.find("size")
        w = float(size.findtext("width") or 0) if size is not None else 0.0
        h = float(size.findtext("height") or 0) if size is not None else 0.0
        items.append({"name": stem, "image": images[stem], "gt": boxes, "w": w, "h": h})
    return items


def balanced_sample(items: list[dict], limit: int, seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    with_p = [it for it in items if it["gt"]]
    without = [it for it in items if not it["gt"]]
    rng.shuffle(with_p)
    rng.shuffle(without)
    half = limit // 2
    pick = with_p[:half] + without[: limit - min(half, len(with_p))]
    rng.shuffle(pick)
    return pick


# ---------------------------------------------------------------- image helpers

def brightness(path: str) -> float:
    with Image.open(path) as im:
        return float(np.asarray(im.convert("L").resize((160, 120))).mean())


def darken(src: str, dst: str, seed: int) -> None:
    """Simulated night: much less light + a little sensor noise."""
    rng = np.random.default_rng(seed)
    with Image.open(src) as im:
        a = np.asarray(im.convert("RGB")).astype(np.float32) / 255.0
    a = np.power(a, 2.2) * 0.45
    a = a + rng.normal(0, 0.015, a.shape)
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(dst, quality=90)


def enhance_night(src: str, dst: str) -> None:
    """Same night enhancement as the app's dashcam: stretch contrast, then lift shadows (gamma 0.6)."""
    with Image.open(src) as im:
        a = np.asarray(im.convert("RGB")).astype(np.float32)
    lum = a @ np.array([0.30, 0.59, 0.11], dtype=np.float32)
    lo, hi = np.percentile(lum, 2), np.percentile(lum, 99)
    t = np.clip((a - lo) / max(hi - lo, 1.0), 0, 1)
    Image.fromarray((np.power(t, 0.6) * 255).astype(np.uint8)).save(dst, quality=90)


# ---------------------------------------------------------------- scoring

def to_xyxy(p: dict) -> tuple[float, float, float, float]:
    x, y, w, h = (float(p.get(k) or 0) for k in ("x", "y", "width", "height"))
    return x - w / 2, y - h / 2, x + w / 2, y + h / 2


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds: list[dict], gt: list[tuple], thr: float) -> tuple[int, int, int]:
    """Greedy matching, most confident prediction first. Returns (TP, FP, FN)."""
    preds = sorted((p for p in preds if p["confidence"] >= thr), key=lambda p: -p["confidence"])
    used, tp = set(), 0
    for p in preds:
        box = to_xyxy(p)
        best, best_i = 0.0, None
        for i, g in enumerate(gt):
            if i not in used:
                v = iou(box, g)
                if v > best:
                    best, best_i = v, i
        if best_i is not None and best >= IOU_MATCH:
            used.add(best_i)
            tp += 1
    return tp, len(preds) - tp, len(gt) - tp


def prf(tp: int, fp: int, fn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3), "tp": tp, "fp": fp, "fn": fn}


def image_level(rows: list[dict], thr: float) -> dict:
    tp = fp = fn = tn = 0
    for r in rows:
        actual = r["gt_count"] > 0
        predicted = any(p["confidence"] >= thr for p in r["preds"])
        if actual and predicted:
            tp += 1
        elif predicted:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1
    total = tp + fp + fn + tn
    out = prf(tp, fp, fn)
    out.update({"tn": tn, "accuracy": round((tp + tn) / total, 3) if total else 0.0})
    return out


def box_level(rows: list[dict], thr: float) -> dict:
    tp = fp = fn = 0
    for r in rows:
        a, b, c = match(r["preds"], r["gt"], thr)
        tp, fp, fn = tp + a, fp + b, fn + c
    return prf(tp, fp, fn)


# ---------------------------------------------------------------- running the model

def run_model(paths: list[str], workers: int) -> list[list[dict]]:
    def one(path):
        try:
            det = detect_road_hazards(path, confidence_threshold=0.01)
            return [p for p in det.get("predictions", []) if p.get("category") != "obstacle"]
        except Exception as exc:  # keep going if one image fails
            print(f"  ! {os.path.basename(path)}: {exc}")
            return None

    done, results = 0, [None] * len(paths)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, res in enumerate(pool.map(one, paths)):
            results[i] = res
            done += 1
            if done % 10 == 0 or done == len(paths):
                print(f"  checked {done}/{len(paths)} images")
    return results


def save_confusion_png(cm: dict, thr: float, path: str) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  (install matplotlib to also get confusion_matrix.png)")
        return
    grid = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]])
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(grid, cmap="Blues")
    for (i, j), v in np.ndenumerate(grid):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=18,
                color="white" if v > grid.max() / 2 else "black")
    ax.set_xticks([0, 1], ["Predicted:\npothole", "Predicted:\nno pothole"])
    ax.set_yticks([0, 1], ["Actual:\npothole", "Actual:\nno pothole"])
    ax.set_title(f"Image-level confusion matrix (conf ≥ {thr})")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_examples(rows: list[dict], thr: float, folder: str, n: int = 8) -> None:
    os.makedirs(folder, exist_ok=True)
    picked = [r for r in rows if r["gt"] or r["preds"]][:n]
    for r in picked:
        with Image.open(r["image"]) as im:
            im = im.convert("RGB")
            d = ImageDraw.Draw(im)
            for g in r["gt"]:
                d.rectangle(g, outline=(0, 220, 0), width=4)          # green = labelled pothole
            for p in r["preds"]:
                if p["confidence"] >= thr:
                    d.rectangle(to_xyxy(p), outline=(255, 40, 40), width=4)   # red = model
                    d.text((to_xyxy(p)[0] + 4, to_xyxy(p)[1] + 4), f"{p['confidence']:.2f}", fill=(255, 40, 40))
            im.save(os.path.join(folder, f"{r['name']}.jpg"), quality=85)


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="Evaluate the pothole model on RDD2022 India")
    ap.add_argument("--data", required=True, help="folder where RDD2022_India was extracted")
    ap.add_argument("--limit", type=int, default=200, help="how many images (each costs 1 Roboflow call)")
    ap.add_argument("--conf", type=float, default=0.5, help="main confidence threshold to report")
    ap.add_argument("--workers", type=int, default=4, help="images checked at the same time")
    ap.add_argument("--night-test", action="store_true", help="also test simulated night, with/without enhancement")
    ap.add_argument("--split", default="",
                    help="only use images from this folder, e.g. test or valid (images the model never trained on)")
    ap.add_argument("--pothole-label", action="append", default=[],
                    help="class name that means pothole in this dataset (can be given more than once)")
    args = ap.parse_args()

    counts = class_counts(args.data)
    print("Classes in this dataset (name: number of boxes):")
    for name, n in counts.most_common():
        mark = "  <- counted as pothole" if name.lower() in POTHOLE_LABELS or name in args.pothole_label else ""
        print(f"  {name!r}: {n}{mark}")
    if args.pothole_label:
        POTHOLE_LABELS.update(l.lower() for l in args.pothole_label)
    if not any(name.lower() in POTHOLE_LABELS for name in counts):
        raise SystemExit("\nNone of these class names is recognised as 'pothole'. Run again with\n"
                         "  --pothole-label \"<the name above that means pothole>\"")

    items = load_dataset(args.data)
    if args.split:
        key = os.sep + args.split.strip("/\\") + os.sep
        items = [it for it in items if key in os.path.normpath(it["image"]) + os.sep]
        print(f"Using only the '{args.split}' folder: {len(items)} images.")
    if not items:
        raise SystemExit(f"No labelled images found under '{args.data}'. Check the path (it should contain .jpg and .xml files).")
    n_with = sum(1 for it in items if it["gt"])
    print(f"Found {len(items)} labelled images ({n_with} with potholes).")

    sample = balanced_sample(items, args.limit)
    print(f"Checking {len(sample)} images with your model (cached results are reused)...")
    preds = run_model([it["image"] for it in sample], args.workers)

    rows = []
    for it, p in zip(sample, preds):
        if p is None:
            continue
        b = brightness(it["image"])
        rows.append({**it, "preds": p, "gt_count": len(it["gt"]), "brightness": round(b, 1), "dark": b < DARK_BRIGHTNESS})

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "per_image.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "labelled_potholes", "detections_at_conf", "max_confidence", "brightness", "dark"])
        for r in rows:
            w.writerow([r["name"], r["gt_count"], sum(1 for p in r["preds"] if p["confidence"] >= args.conf),
                        round(max((p["confidence"] for p in r["preds"]), default=0.0), 3), r["brightness"], r["dark"]])

    with open(os.path.join(OUT_DIR, "thresholds.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["confidence", "box_precision", "box_recall", "box_f1", "image_accuracy", "image_precision", "image_recall"])
        for t in THRESHOLDS:
            bl, il = box_level(rows, t), image_level(rows, t)
            w.writerow([t, bl["precision"], bl["recall"], bl["f1"], il["accuracy"], il["precision"], il["recall"]])

    def area_share(box, r):
        img_w, img_h = r["w"], r["h"]
        if not img_w or not img_h:
            with Image.open(r["image"]) as im:
                img_w, img_h = im.size
        return max(0.0, (box[2] - box[0]) * (box[3] - box[1])) / (img_w * img_h)

    pred_shares = [area_share(to_xyxy(p), r) for r in rows for p in r["preds"] if p["confidence"] >= args.conf]
    gt_shares = [area_share(g, r) for r in rows for g in r["gt"]]
    box_sizes = {
        "model_box_median_share_of_image": round(float(np.median(pred_shares)), 3) if pred_shares else None,
        "model_boxes_covering_over_half_the_image": sum(v > 0.5 for v in pred_shares),
        "model_boxes_total": len(pred_shares),
        "label_box_median_share_of_image": round(float(np.median(gt_shares)), 3) if gt_shares else None,
    }

    metrics = {
        "images_evaluated": len(rows),
        "box_sizes": box_sizes,
        "confidence_threshold": args.conf,
        "iou_match": IOU_MATCH,
        "box_level": box_level(rows, args.conf),
        "image_level": image_level(rows, args.conf),
        "by_lighting": {
            "day": {"images": sum(not r["dark"] for r in rows), **box_level([r for r in rows if not r["dark"]], args.conf)},
            "dark": {"images": sum(r["dark"] for r in rows), **box_level([r for r in rows if r["dark"]], args.conf)},
        },
    }

    if args.night_test:
        print("Night test: darkening the photos that contain potholes...")
        night_dir = os.path.join(OUT_DIR, "night_test")
        os.makedirs(night_dir, exist_ok=True)
        test_rows = [r for r in rows if r["gt"] and not r["dark"]]
        dark_paths, enh_paths = [], []
        for i, r in enumerate(test_rows):
            dp = os.path.join(night_dir, f"{r['name']}_dark.jpg")
            ep = os.path.join(night_dir, f"{r['name']}_enhanced.jpg")
            darken(r["image"], dp, seed=i)
            enhance_night(dp, ep)
            dark_paths.append(dp)
            enh_paths.append(ep)
        dark_preds = run_model(dark_paths, args.workers)
        enh_preds = run_model(enh_paths, args.workers)
        dark_rows = [{**r, "preds": p} for r, p in zip(test_rows, dark_preds) if p is not None]
        enh_rows = [{**r, "preds": p} for r, p in zip(test_rows, enh_preds) if p is not None]
        metrics["night_test"] = {
            "images": len(test_rows),
            "original_day": box_level(test_rows, args.conf),
            "simulated_night": box_level(dark_rows, args.conf),
            "simulated_night_enhanced": box_level(enh_rows, args.conf),
        }

    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    save_confusion_png(metrics["image_level"], args.conf, os.path.join(OUT_DIR, "confusion_matrix.png"))
    save_examples(rows, args.conf, os.path.join(OUT_DIR, "examples"))

    # ---- summary
    bl, il = metrics["box_level"], metrics["image_level"]
    print("\n================ RESULTS ================")
    print(f"Images evaluated: {len(rows)}   (confidence >= {args.conf}, IoU >= {IOU_MATCH})")
    print(f"Box level    precision {bl['precision']:.2f}   recall {bl['recall']:.2f}   F1 {bl['f1']:.2f}"
          f"   (TP {bl['tp']}, FP {bl['fp']}, FN {bl['fn']})")
    print(f"Image level  accuracy {il['accuracy']:.2f}   precision {il['precision']:.2f}   recall {il['recall']:.2f}")
    print(f"             confusion: TP {il['tp']}  FN {il['fn']}  FP {il['fp']}  TN {il['tn']}")
    for k in ("day", "dark"):
        v = metrics["by_lighting"][k]
        print(f"{k:>5} photos: {v['images']:>4}   recall {v['recall']:.2f}   precision {v['precision']:.2f}")
    if "night_test" in metrics:
        nt = metrics["night_test"]
        print(f"\nNight test on {nt['images']} pothole photos (recall = share of potholes found):")
        for k in ("original_day", "simulated_night", "simulated_night_enhanced"):
            print(f"  {k:<26} recall {nt[k]['recall']:.2f}   precision {nt[k]['precision']:.2f}")
    print("\nBest threshold by box F1:")
    best = max(THRESHOLDS, key=lambda t: box_level(rows, t)["f1"])
    print(f"  {best}  ->  {box_level(rows, best)}")
    bs = metrics["box_sizes"]
    print("\nBox sizes (share of the whole picture):")
    if bs["model_box_median_share_of_image"] is not None:
        print(f"  model boxes:    median {bs['model_box_median_share_of_image']:.0%}   "
              f"({bs['model_boxes_covering_over_half_the_image']} of {bs['model_boxes_total']} cover more than half the picture)")
    if bs["label_box_median_share_of_image"] is not None:
        print(f"  labelled boxes: median {bs['label_box_median_share_of_image']:.0%}")
    print(f"\nSaved: {OUT_DIR}/per_image.csv, thresholds.csv, metrics.json, confusion_matrix.png, examples/")


if __name__ == "__main__":
    main()