"""Train the open/closed eye CNN on the MRL Eye Dataset and export it to ONNX.

Designed to run on Google Colab (see ``training/train_eye_cnn_colab.ipynb``)
but works on any machine with PyTorch:

    python training/train_eye_cnn.py --data /path/to/mrlEyes_2018_01 --out models

MRL file names look like ``s0001_00001_0_0_0_0_0_01.png``; the 5th field is the
eye state (0 = closed, 1 = open). The split is by *subject* so the test score
measures generalisation to people the network has never seen.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from driver_monitor.eye_cnn import INPUT_SIZE, preprocess  # noqa: E402  (same preprocessing as the app)

CLASSES = ["closed", "open"]

# Subject-level split (37 subjects in MRL). Fixed so results are reproducible.
TEST_SUBJECTS = {"s0001", "s0009", "s0017", "s0025", "s0033"}
VAL_SUBJECTS = {"s0005", "s0013", "s0021", "s0029", "s0037", "s0003"}


class EyeNet(nn.Module):
    """Small VGG-style CNN, ~0.4M parameters, 32x32 grayscale input."""

    def __init__(self, num_classes: int = 2):
        super().__init__()

        def block(cin, cout, n):
            layers = []
            for i in range(n):
                layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
                           nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            layers.append(nn.MaxPool2d(2))
            return layers

        self.features = nn.Sequential(*block(1, 32, 2), *block(32, 64, 2), *block(64, 128, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.4),
            nn.Linear(128 * (INPUT_SIZE // 8) ** 2, 128), nn.ReLU(inplace=True),
            nn.Dropout(0.3), nn.Linear(128, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x))


def scan_mrl(root: Path):
    items = {"train": [], "val": [], "test": []}
    for path in root.rglob("*.png"):
        parts = path.stem.split("_")
        if len(parts) < 5:
            continue
        subject, state = parts[0], int(parts[4])
        split = "test" if subject in TEST_SUBJECTS else "val" if subject in VAL_SUBJECTS else "train"
        items[split].append((str(path), 1 if state == 1 else 0))  # index into CLASSES
    return items


class EyeDataset(Dataset):
    def __init__(self, items, augment: bool):
        self.items, self.augment = items, augment

    def __len__(self):
        return len(self.items)

    def _augment(self, img):
        h, w = img.shape
        # Random crop/zoom: the app's landmark-based crops vary in tightness.
        scale = random.uniform(0.75, 1.0)
        ch, cw = int(h * scale), int(w * scale)
        y0, x0 = random.randint(0, h - ch), random.randint(0, w - cw)
        img = img[y0:y0 + ch, x0:x0 + cw]
        if random.random() < 0.5:
            img = cv2.flip(img, 1)
        angle = random.uniform(-15, 15)
        m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), angle, 1.0)
        img = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REFLECT)
        # Brightness / contrast / gamma to bridge infrared (MRL) vs. webcam images.
        img = img.astype(np.float32)
        img = img * random.uniform(0.6, 1.4) + random.uniform(-40, 40)
        img = np.clip(img, 0, 255)
        img = 255.0 * (img / 255.0) ** random.uniform(0.7, 1.5)
        if random.random() < 0.3:
            k = random.choice([3, 5])
            img = cv2.GaussianBlur(img, (k, k), 0)
        if random.random() < 0.3:
            img = img + np.random.normal(0, random.uniform(2, 10), img.shape)
        return np.clip(img, 0, 255).astype(np.uint8)

    def __getitem__(self, i):
        path, label = self.items[i]
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if self.augment:
            img = self._augment(img)
        x = preprocess(img)[None]  # 1,H,W
        return torch.from_numpy(x), label


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, labels = [], []
    for x, y in loader:
        out = model(x.to(device, non_blocking=True))
        preds.append(out.argmax(1).cpu())
        labels.append(y)
    p, t = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    cm = np.zeros((2, 2), dtype=int)
    for a, b in zip(t, p):
        cm[a, b] += 1
    acc = float((p == t).mean())
    # "closed" (index 0) is the safety-critical positive class.
    tp, fn, fp = cm[0, 0], cm[0, 1], cm[1, 0]
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"accuracy": acc, "closed_precision": float(precision), "closed_recall": float(recall),
            "closed_f1": float(f1), "confusion_matrix": cm.tolist(), "n": int(len(t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="extracted mrlEyes_2018_01 folder")
    ap.add_argument("--out", default=ROOT / "models", type=Path)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="debug: use at most N images per split")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    items = scan_mrl(args.data)
    if args.limit:
        items = {k: random.sample(v, min(len(v), args.limit)) for k, v in items.items()}
    for k, v in items.items():
        closed = sum(1 for _, y in v if y == 0)
        print(f"{k:5s}: {len(v):6d} images ({closed} closed / {len(v) - closed} open)")
    if not items["train"]:
        sys.exit(f"No MRL images found under {args.data}")

    loaders = {
        "train": DataLoader(EyeDataset(items["train"], True), args.batch, shuffle=True,
                            num_workers=args.workers, pin_memory=True, drop_last=True),
        "val": DataLoader(EyeDataset(items["val"], False), args.batch, num_workers=args.workers),
        "test": DataLoader(EyeDataset(items["test"], False), args.batch, num_workers=args.workers),
    }
    model = EyeNet().to(device)
    print(f"device={device} params={sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(loaders["train"]))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    scaler = torch.amp.GradScaler(enabled=device == "cuda")

    args.out.mkdir(parents=True, exist_ok=True)
    best_f1, history = -1.0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, enabled=device == "cuda"):
                loss = loss_fn(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(y); n += len(y)
        val = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "train_loss": total / n, **{f"val_{k}": v for k, v in val.items()
                                                                     if k != "confusion_matrix"}})
        print(f"epoch {epoch:2d} loss {total / n:.4f} val_acc {val['accuracy']:.4f} "
              f"val_closed_f1 {val['closed_f1']:.4f} ({time.time() - t0:.0f}s)")
        if val["closed_f1"] > best_f1:
            best_f1 = val["closed_f1"]
            torch.save(model.state_dict(), args.out / "eye_cnn.pt")

    model.load_state_dict(torch.load(args.out / "eye_cnn.pt", map_location=device))
    test = evaluate(model, loaders["test"], device)
    print("TEST (unseen subjects):", json.dumps(test, indent=2))

    # ---- export to ONNX for OpenCV DNN
    model.eval().cpu()
    dummy = torch.zeros(1, 1, INPUT_SIZE, INPUT_SIZE)
    onnx_path = args.out / "eye_cnn.onnx"
    torch.onnx.export(model, dummy, str(onnx_path), input_names=["input"], output_names=["logits"],
                      opset_version=12, dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
                      dynamo=False)

    # Check OpenCV's DNN gives the same answer as PyTorch.
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    sample = torch.stack([loaders["test"].dataset[i][0] for i in range(min(16, len(loaders["test"].dataset)))])
    net.setInput(sample.numpy())
    diff = float(np.abs(net.forward() - model(sample).detach().numpy()).max())
    print(f"ONNX/OpenCV vs PyTorch max |diff| = {diff:.2e}")

    meta = {"classes": CLASSES, "input_size": INPUT_SIZE, "dataset": "MRL Eye Dataset (2018)",
            "split": "by subject", "test_subjects": sorted(TEST_SUBJECTS), "val_subjects": sorted(VAL_SUBJECTS),
            "test_metrics": test, "best_val_closed_f1": best_f1, "epochs": args.epochs,
            "opencv_parity_max_abs_diff": diff, "history": history}
    (args.out / "eye_cnn.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {onnx_path} and {args.out / 'eye_cnn.json'}")


if __name__ == "__main__":
    main()
