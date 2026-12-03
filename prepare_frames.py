# =====================================================================
# Cut labeled frames out of a video into class folders for training.
#
#   python3 prepare_frames.py --csv frames.csv
#
# frames.csv columns: video,start,end,class     (class = c0 ... c9)
#   c0 safe driving      c1 texting right      c2 phone right     c3 texting left
#   c4 phone left        c5 radio              c6 drinking        c7 reaching behind
#   c8 hair/makeup       c9 talking to passenger
# Frames go to extra_frames/train/<class>/ . Do NOT include any time range
# that is also in your test labels (labels_test.csv).
# =====================================================================
import argparse
import csv
import os

from evaluate import FrameReader, parse_time   # reuses the video reader from evaluate.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="frames.csv")
    ap.add_argument("--out", default="extra_frames/train")
    ap.add_argument("--interval", type=float, default=0.5, help="seconds between saved frames")
    args = ap.parse_args()

    readers, counts = {}, {}
    with open(args.csv, newline="") as f:
        for row in csv.DictReader(f):
            video, cls = row["video"].strip(), row["class"].strip()
            if not (cls.startswith("c") and cls[1:].isdigit() and 0 <= int(cls[1:]) <= 9):
                raise SystemExit(f"Bad class '{cls}'. Use c0 ... c9.")
            if not os.path.isfile(video):
                raise SystemExit(f"Can't find the video '{video}' (looked in {os.getcwd()}).")
            if video not in readers:
                readers[video] = FrameReader(video)
            folder = os.path.join(args.out, cls)
            os.makedirs(folder, exist_ok=True)
            stem = os.path.splitext(os.path.basename(video))[0]
            t, end = parse_time(row["start"]) + args.interval / 2, parse_time(row["end"])
            while t < end:
                im = readers[video].get(t)
                if im is not None:
                    im.thumbnail((640, 640))
                    im.save(os.path.join(folder, f"{stem}_{t:07.1f}.jpg"), quality=92)
                    counts[cls] = counts.get(cls, 0) + 1
                t += args.interval
    print("Saved frames per class:", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
