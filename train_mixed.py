# =====================================================================
# Train on State Farm PLUS your own labeled frames (extra_frames/train).
#
#   python3 prepare_frames.py --csv frames.csv     (once, first)
#   python3 train_mixed.py
#
# Saves mobilenet_mixed.pth and model_mixed.onnx (your current model.onnx is NOT touched).
# Ctrl+C stops training and still saves what it has so far.
# Score it on footage it never saw:
#   python3 evaluate.py --labels labels_test.csv --weights mobilenet_mixed.pth --out mixed_frames.csv
# =====================================================================
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets, models, transforms

DATA_DIR = "state-farm-distracted-driver-detection"
CSV_PATH = os.path.join(DATA_DIR, "driver_imgs_list.csv")
IMG_DIR = os.path.join(DATA_DIR, "imgs", "train")
EXTRA_DIR = os.path.join("extra_frames", "train")

IMG_SIZE = 160        # must match SIZE in index.html
EPOCHS = 5
BATCH_SIZE = 64
NUM_WORKERS = 4       # set to 0 if you get multiprocessing errors
HELD_OUT_DRIVERS = 4
EXTRA_REPEAT = 15     # your few frames are shown this many times per epoch so they aren't drowned out

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


class FixedFolder(datasets.ImageFolder):
    """Always maps c0..c9 to 0..9, even if some class folders are missing."""
    def find_classes(self, directory):
        classes = [f"c{i}" for i in range(10)]
        return classes, {c: i for i, c in enumerate(classes)}


def main():
    for p in (CSV_PATH, IMG_DIR, EXTRA_DIR):
        if not os.path.exists(p):
            raise SystemExit(f"Can't find '{p}'. Run from the project folder"
                             + (" and run prepare_frames.py first." if p == EXTRA_DIR else "."))

    device = torch.device("cuda" if torch.cuda.is_available()
                          else "mps" if torch.backends.mps.is_available() else "cpu")
    print("Training on:", device)

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(1.1, 1.8)),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    sf_train = datasets.ImageFolder(IMG_DIR, transform=train_tf)
    sf_val = datasets.ImageFolder(IMG_DIR, transform=val_tf)
    extra = FixedFolder(EXTRA_DIR, transform=train_tf, allow_empty=True)   # most class folders are empty on purpose
    print("Your extra frames per class:", {extra.classes[k]: v for k, v in
                                          sorted(__import__("collections").Counter(extra.targets).items())})

    df = pd.read_csv(CSV_PATH)
    img_to_subject = dict(zip(df["img"], df["subject"]))
    val_subjects = set(sorted(df["subject"].unique())[-HELD_OUT_DRIVERS:])
    train_idx, val_idx = [], []
    for i, (path, _) in enumerate(sf_train.samples):
        (val_idx if img_to_subject[os.path.basename(path)] in val_subjects else train_idx).append(i)

    train_set = ConcatDataset([Subset(sf_train, train_idx)] + [extra] * EXTRA_REPEAT)
    print(f"State Farm train: {len(train_idx)} | your frames x{EXTRA_REPEAT}: {len(extra) * EXTRA_REPEAT} "
          f"| State Farm validation (unseen drivers): {len(val_idx)}")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS,
                              persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(Subset(sf_val, val_idx), batch_size=BATCH_SIZE, num_workers=NUM_WORKERS,
                            persistent_workers=NUM_WORKERS > 0)

    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    model.classifier[1] = nn.Linear(model.last_channel, 10)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=EPOCHS, steps_per_epoch=len(train_loader))

    try:
        for epoch in range(EPOCHS):
            model.train()
            running = 0.0
            for step, (imgs, labels) in enumerate(train_loader):
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                loss = criterion(model(imgs), labels)
                loss.backward()
                optimizer.step()
                scheduler.step()
                running += loss.item()
                if step % 50 == 0:
                    print(f"  epoch {epoch+1} batch {step}/{len(train_loader)} loss {loss.item():.3f}", flush=True)
            model.eval()
            correct = total = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    correct += (model(imgs).argmax(1) == labels).sum().item()
                    total += labels.size(0)
            print(f"Epoch {epoch+1}/{EPOCHS} | train loss {running/len(train_loader):.3f} | "
                  f"State Farm val acc (unseen drivers) {correct/total:.2%}", flush=True)
    except KeyboardInterrupt:
        print("\nStopped early - saving what we have.")

    model.eval().cpu()
    torch.save(model.state_dict(), "mobilenet_mixed.pth")
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    args = dict(input_names=["input"], output_names=["logits"],
                dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}}, opset_version=17)
    try:
        torch.onnx.export(model, dummy, "model_mixed.onnx", dynamo=False, **args)
    except TypeError:
        torch.onnx.export(model, dummy, "model_mixed.onnx", **args)
    print("Saved mobilenet_mixed.pth and model_mixed.onnx")


if __name__ == "__main__":
    main()
