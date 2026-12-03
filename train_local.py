# =====================================================================
# Retrain the distraction model on YOUR computer (no Colab needed).
# Pretrained MobileNetV2 + augmentation + split by driver -> model.onnx
#
# Run from your project folder (the one containing
# "state-farm-distracted-driver-detection/"):
#
#     python3 -m pip install pandas
#     python3 train_local.py
#
# You can press Ctrl+C at any time: it will stop training and still
# export the best model it has so far.
# =====================================================================
import os
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # Mac GPU: fall back to CPU if an op is missing

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models

# ---------------- settings ----------------
DATA_DIR = "state-farm-distracted-driver-detection"
CSV_PATH = os.path.join(DATA_DIR, "driver_imgs_list.csv")
IMG_DIR = os.path.join(DATA_DIR, "imgs", "train")

IMG_SIZE = 160      # index.html must use the same number (SIZE)
EPOCHS = 5          # lower to 3 if each epoch is very slow
BATCH_SIZE = 64
NUM_WORKERS = 4     # parallel image loading; set to 0 if you get multiprocessing errors
HELD_OUT_DRIVERS = 4

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def main():
    for p in (CSV_PATH, IMG_DIR):
        if not os.path.exists(p):
            raise SystemExit(f"Can't find '{p}'. Run this script from the folder that contains "
                             f"'{DATA_DIR}/'.")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")      # Apple Silicon GPU
    else:
        device = torch.device("cpu")
    print("Training on:", device)

    # NOTE: no horizontal flip on purpose. Flipping would turn "texting right"
    # into "texting left" and silently mislabel the data.
    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(IMG_SIZE, scale=(0.6, 1.0), ratio=(1.1, 1.5)),
        transforms.RandomRotation(8),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

    train_ds = datasets.ImageFolder(IMG_DIR, transform=train_tf)
    val_ds = datasets.ImageFolder(IMG_DIR, transform=val_tf)
    print("Classes:", train_ds.classes)       # must be c0 ... c9 in this order

    # Split by DRIVER so validation accuracy reflects people the model has never seen
    df = pd.read_csv(CSV_PATH)
    img_to_subject = dict(zip(df["img"], df["subject"]))
    subjects = sorted(df["subject"].unique())
    val_subjects = set(subjects[-HELD_OUT_DRIVERS:])

    train_idx, val_idx = [], []
    for i, (path, _) in enumerate(train_ds.samples):
        (val_idx if img_to_subject[os.path.basename(path)] in val_subjects else train_idx).append(i)
    print(f"Train images: {len(train_idx)} | Validation images (unseen drivers): {len(val_idx)}")

    train_loader = DataLoader(Subset(train_ds, train_idx), batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)
    val_loader = DataLoader(Subset(val_ds, val_idx), batch_size=BATCH_SIZE,
                            num_workers=NUM_WORKERS, persistent_workers=NUM_WORKERS > 0)

    # ---------------- model ----------------
    model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)   # ImageNet-pretrained
    model.classifier[1] = nn.Linear(model.last_channel, 10)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)   # stops it being 99% sure of everything
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, epochs=EPOCHS, steps_per_epoch=len(train_loader))

    # ---------------- training ----------------
    best_acc, best_state = 0.0, None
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
            acc = correct / total
            print(f"Epoch {epoch+1}/{EPOCHS} | train loss {running/len(train_loader):.3f} | "
                  f"val acc on unseen drivers {acc:.2%}", flush=True)
            if acc > best_acc:
                best_acc = acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, "mobilenet_best.pth")
    except KeyboardInterrupt:
        print("\nStopped early - exporting the best model so far.")

    if best_state is None:
        raise SystemExit("No finished epoch yet, so there is nothing to export.")
    model.load_state_dict(best_state)
    print(f"Best validation accuracy: {best_acc:.2%}")

    # ---------------- export to ONNX ----------------
    model.eval().cpu()
    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    export_args = dict(
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    try:
        # dynamo=False keeps everything in one model.onnx file
        torch.onnx.export(model, dummy, "model.onnx", dynamo=False, **export_args)
    except TypeError:
        torch.onnx.export(model, dummy, "model.onnx", **export_args)
    print("Saved model.onnx (%.1f MB)" % (os.path.getsize("model.onnx") / 1e6))

    # Optional sanity check (skipped if onnxruntime isn't installed)
    try:
        import onnxruntime as ort
        sess = ort.InferenceSession("model.onnx")
        x = torch.randn(4, 3, IMG_SIZE, IMG_SIZE)
        with torch.no_grad():
            torch_out = model(x).numpy()
        onnx_out = sess.run(None, {"input": x.numpy()})[0]
        print("Max difference PyTorch vs ONNX:", float(np.abs(torch_out - onnx_out).max()), "(should be tiny)")
    except ImportError:
        print("onnxruntime not installed - skipped the sanity check (that's fine).")


if __name__ == "__main__":
    main()
