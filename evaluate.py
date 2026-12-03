# =====================================================================
# Score a trained model on labeled video footage.
#
# You give it a video and a CSV saying which time ranges are safe or
# distracted. It samples frames from those ranges, runs the model, and
# reports how often it is right on each kind.
#
#   python3 evaluate.py --video Demovid.mp4 --labels labels.csv
#
# labels.csv columns:   start,end,label          (label = safe | distracted)
# Optional extra column: video   (lets one CSV cover several videos)
# Times can be seconds (95), m:ss (1:35) or h:mm:ss.
#
# IMPORTANT: never train on the footage you evaluate on.
# =====================================================================
import argparse
import csv
import io
import os
import shutil
import subprocess
from collections import Counter

CLASS_NAMES = [
    "Safe Driving", "Texting - Right", "Talking on phone - Right", "Texting - Left",
    "Talking on phone - Left", "Operating radio", "Drinking", "Reaching behind",
    "Not focused", "Talking to passenger",
]
THRESHOLDS = [0, 50, 60, 70, 80, 90]     # confidence cutoffs to compare


def parse_time(s):
    secs = 0.0
    for part in s.strip().split(":"):
        secs = secs * 60 + float(part)
    return secs


def read_labels(path, default_video):
    rows = []
    with open(path, newline="") as f:
        for i, row in enumerate(csv.DictReader(f), start=2):
            label = row["label"].strip().lower()
            if label not in ("safe", "distracted"):
                raise SystemExit(f"{path} line {i}: label must be 'safe' or 'distracted', got '{label}'")
            video = (row.get("video") or default_video or "").strip()
            if not video:
                raise SystemExit("No video given: use --video or add a 'video' column to the CSV.")
            rows.append({"video": video, "start": parse_time(row["start"]),
                         "end": parse_time(row["end"]), "label": label})
    if not rows:
        raise SystemExit(f"{path} has no label rows.")
    return rows


class FrameReader:
    """Reads single frames at a given time. Uses OpenCV if installed, otherwise ffmpeg."""
    def __init__(self, path):
        self.path = path
        self.cv2 = None
        try:
            import cv2
            cap = cv2.VideoCapture(path)
            if cap.isOpened():
                self.cv2, self.cap = cv2, cap
        except ImportError:
            pass
        if self.cv2 is None and shutil.which("ffmpeg") is None:
            raise SystemExit("Need opencv-python-headless (pip install opencv-python-headless) "
                             "or ffmpeg (brew install ffmpeg) to read video frames.")

    def get(self, t):
        from PIL import Image
        if self.cv2 is not None:
            self.cap.set(self.cv2.CAP_PROP_POS_MSEC, t * 1000)
            ok, frame = self.cap.read()
            if not ok:
                return None
            return Image.fromarray(self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB))
        out = subprocess.run(
            ["ffmpeg", "-v", "error", "-ss", f"{t:.3f}", "-i", self.path, "-frames:v", "1",
             "-f", "image2pipe", "-vcodec", "png", "-"], capture_output=True).stdout
        return Image.open(io.BytesIO(out)).convert("RGB") if out else None


def build_model(num_classes=10):
    # If you switch to a different network later, change this function to match it.
    import torch.nn as nn
    from torchvision import models
    m = models.mobilenet_v2(weights=None)
    m.classifier[1] = nn.Linear(m.last_channel, num_classes)
    return m


def predict(images, weights, img_size):
    """Returns [(class_id, confidence_percent), ...] for a list of PIL images."""
    import torch
    from torchvision import transforms
    model = build_model()
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    out = []
    with torch.no_grad():
        for i in range(0, len(images), 32):
            batch = torch.stack([tf(im) for im in images[i:i + 32]])
            probs = torch.softmax(model(batch), dim=1)
            confs, idxs = probs.max(dim=1)
            out += [(int(c), float(p) * 100) for c, p in zip(idxs, confs)]
    return out


def pct(num, den):
    return f"{100 * num / den:5.1f}%" if den else "  n/a "


def metrics(records, min_conf):
    tp = fn = tn = fp = 0
    for r in records:
        flagged = r["pred"] != 0 and r["conf"] >= min_conf
        if r["truth"] == "distracted":
            tp += flagged; fn += not flagged
        else:
            fp += flagged; tn += not flagged
    return tp, fn, tn, fp


def main():
    ap = argparse.ArgumentParser(description="Score a model on labeled driving video.")
    ap.add_argument("--video", help="video file (used when the CSV has no 'video' column)")
    ap.add_argument("--labels", default="labels.csv")
    ap.add_argument("--weights", default="mobilenet_best.pth")
    ap.add_argument("--img-size", type=int, default=160, help="must match training (default 160)")
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between sampled frames")
    ap.add_argument("--out", default="eval_frames.csv", help="per-frame results are saved here")
    args = ap.parse_args()

    rows = read_labels(args.labels, args.video)

    # Fail early with a clear message if a video can't be found
    for v in sorted({r["video"] for r in rows}):
        if not os.path.isfile(v):
            raise SystemExit(f"Can't find the video '{v}'.\n"
                             f"I looked relative to this folder: {os.getcwd()}\n"
                             f"Put the video in that folder, or write its full path in the 'video' column of {args.labels}.")

    # 1. Sample frames inside the labeled ranges only
    images, meta, readers = [], [], {}
    for row in rows:
        if row["video"] not in readers:
            readers[row["video"]] = FrameReader(row["video"])
        reader = readers[row["video"]]
        t = row["start"] + args.interval / 2
        while t < row["end"]:
            im = reader.get(t)
            if im is not None:
                images.append(im)
                meta.append({"video": row["video"], "t": t, "truth": row["label"]})
            t += args.interval
    if not images:
        raise SystemExit("No frames could be read. Check the video path and the time ranges.")
    print(f"Sampled {len(images)} frames "
          f"({sum(m['truth'] == 'safe' for m in meta)} safe, "
          f"{sum(m['truth'] == 'distracted' for m in meta)} distracted).")

    # 2. Run the model
    preds = predict(images, args.weights, args.img_size)
    records = [{**m, "pred": p, "conf": c} for m, (p, c) in zip(meta, preds)]

    # 3. Report
    n_safe = sum(r["truth"] == "safe" for r in records)
    n_bad = len(records) - n_safe
    print("\nconfidence cutoff | catches distracted | leaves safe alone | precision | balanced accuracy")
    print("------------------+--------------------+-------------------+-----------+------------------")
    for mc in THRESHOLDS:
        tp, fn, tn, fp = metrics(records, mc)
        recall = tp / (tp + fn) if tp + fn else None
        spec = tn / (tn + fp) if tn + fp else None
        bal = (recall + spec) / 2 if recall is not None and spec is not None else None
        print(f"     >= {mc:>3}%      |      {pct(tp, tp + fn)}        |      {pct(tn, tn + fp)}       |  "
              f"{pct(tp, tp + fp)}  |      {'  n/a ' if bal is None else f'{100 * bal:5.1f}%'}")

    for truth in ("safe", "distracted"):
        c = Counter(CLASS_NAMES[r["pred"]] for r in records if r["truth"] == truth)
        if c:
            print(f"\nOn frames that are really {truth.upper()}, the model said:")
            for name, k in c.most_common(4):
                print(f"   {name}: {k}")

    if min(n_safe, n_bad) < 30:
        print("\nWARNING: fewer than 30 frames in one of the groups. These numbers are rough; "
              "add more labeled footage before drawing conclusions.")
    print("\nHow to read this: 'catches distracted' alone can be gamed by flagging everything, and "
          "'leaves safe alone' alone by flagging nothing. A good model is high on both.")

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "time_s", "truth", "predicted", "confidence"])
        for r in records:
            w.writerow([r["video"], f"{r['t']:.1f}", r["truth"], CLASS_NAMES[r["pred"]], f"{r['conf']:.1f}"])
    print(f"Per-frame results saved to {args.out}")


if __name__ == "__main__":
    main()
