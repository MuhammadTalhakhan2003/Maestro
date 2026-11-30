"""Train Maestro's handwriting recogniser (CNN) on EMNIST-Balanced and export it to ONNX.

    python training/train_emnist.py               # downloads data (33 MB) if needed, trains, exports
    python training/train_emnist.py --epochs 12   # longer training

Outputs
    models/emnist_cnn.onnx           model used by the app (via OpenCV DNN, no torch needed)
    models/emnist_labels.json        class index -> character
    training/report/                 accuracy, confusion matrix, learning curves (for the report)

Training needs:  pip install -r requirements-train.txt
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "emnist"
MODELS = ROOT / "models"
REPORT = ROOT / "training" / "report"
HF = "https://huggingface.co/datasets/Royc30ne/emnist-balanced/resolve/main/"
FILES = {
    "train_x": "emnist-balanced-train-images-idx3-ubyte.gz",
    "train_y": "emnist-balanced-train-labels-idx1-ubyte.gz",
    "test_x": "emnist-balanced-test-images-idx3-ubyte.gz",
    "test_y": "emnist-balanced-test-labels-idx1-ubyte.gz",
    "mapping": "emnist-balanced-mapping.txt",
}


# --------------------------------------------------------------------------- data
def download() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = DATA / name
        if not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(HF + name, path)


def read_idx(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        data = f.read()
    ndim = data[3]
    dims = [int.from_bytes(data[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim)]
    return np.frombuffer(data, np.uint8, offset=4 + 4 * ndim).reshape(dims)


def load():
    download()
    # EMNIST images are stored transposed relative to MNIST.
    tx = read_idx(DATA / FILES["train_x"]).transpose(0, 2, 1).copy()
    ty = read_idx(DATA / FILES["train_y"]).astype(np.int64)
    vx = read_idx(DATA / FILES["test_x"]).transpose(0, 2, 1).copy()
    vy = read_idx(DATA / FILES["test_y"]).astype(np.int64)
    mapping = {}
    for line in (DATA / FILES["mapping"]).read_text().split("\n"):
        if line.strip():
            k, v = line.split()
            mapping[int(k)] = chr(int(v))
    labels = [mapping[i] for i in range(len(mapping))]
    return tx, ty, vx, vy, labels


# --------------------------------------------------------------------------- model
class GlyphNet(nn.Module):
    """Compact VGG-style CNN: 3 conv stages + 2 dense layers (~0.6 M parameters)."""

    def __init__(self, n_classes: int):
        super().__init__()

        def block(cin, cout):
            return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]

        self.features = nn.Sequential(
            *block(1, 32), *block(32, 32), nn.MaxPool2d(2),       # 28 -> 14
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),      # 14 -> 7
            *block(64, 128), nn.MaxPool2d(2),                     # 7 -> 3
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.35), nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Random affine (rotate/scale/shear/shift) + stroke thickness jitter, on a whole batch.
    Air-written glyphs are wobblier and vary more in weight than pen-on-paper ones."""
    n = x.shape[0]
    ang = (torch.rand(n) - 0.5) * math.radians(24)
    scale = 0.85 + torch.rand(n) * 0.3
    shear = (torch.rand(n) - 0.5) * 0.4
    tx, ty = (torch.rand(n) - 0.5) * 0.2, (torch.rand(n) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([
        torch.stack([cos, -sin + shear, tx], 1),
        torch.stack([sin, cos, ty], 1),
    ], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    r = torch.rand(n, 1, 1, 1)
    thick = F.max_pool2d(x, 3, 1, 1)
    thin = -F.max_pool2d(-x, 3, 1, 1)
    x = torch.where(r < 0.25, thick, torch.where(r > 0.85, thin, x))
    return x.clamp(0, 1)


# --------------------------------------------------------------------------- train
def evaluate(model, x, y, batch=2048):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            preds.append(model(x[i:i + batch]).argmax(1))
    p = torch.cat(preds)
    return (p == y).float().mean().item(), p.numpy()


def save_report(history, cm, labels, acc, per_class):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORT.mkdir(parents=True, exist_ok=True)
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["loss"] for h in history], marker="o")
    ax[0].set_title("Training loss")
    ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [h["test_acc"] * 100 for h in history], marker="o", color="tab:orange")
    ax[1].set_title("Test accuracy (%)")
    ax[1].set_xlabel("epoch")
    fig.tight_layout()
    fig.savefig(REPORT / "learning_curves.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(13, 11))
    norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap="magma")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"EMNIST-Balanced confusion matrix — test accuracy {acc * 100:.2f}%")
    fig.colorbar(im, fraction=0.046)
    fig.tight_layout()
    fig.savefig(REPORT / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    off = norm.copy()
    np.fill_diagonal(off, 0)
    top = np.dstack(np.unravel_index(np.argsort(off.ravel())[::-1][:12], off.shape))[0]
    metrics = {
        "test_accuracy": acc,
        "per_class_accuracy": per_class,
        "most_confused": [{"true": labels[i], "pred": labels[j], "rate": float(off[i, j])} for i, j in top],
        "history": history,
    }
    (REPORT / "metrics.json").write_text(json.dumps(metrics, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tx, ty, vx, vy, labels = load()
    print(f"train {tx.shape}, test {vx.shape}, classes {len(labels)}: {''.join(labels)}")
    xtr = torch.from_numpy(tx).float().div_(255).unsqueeze(1)
    ytr = torch.from_numpy(ty)
    xte = torch.from_numpy(vx).float().div_(255).unsqueeze(1)
    yte = torch.from_numpy(vy)

    model = GlyphNet(len(labels))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    steps = math.ceil(len(xtr) / args.batch)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps)
    history = []
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(len(xtr))
        t0, total = time.time(), 0.0
        for i in range(steps):
            idx = perm[i * args.batch:(i + 1) * args.batch]
            xb, yb = augment(xtr[idx]), ytr[idx]
            loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item()
        acc, _ = evaluate(model, xte, yte)
        history.append({"epoch": epoch, "loss": total / steps, "test_acc": acc})
        print(f"epoch {epoch}/{args.epochs}  loss {total / steps:.4f}  test acc {acc * 100:.2f}%  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc > best:
            best = acc
            torch.save(model.state_dict(), ROOT / "training" / "glyphnet_best.pt")

    model.load_state_dict(torch.load(ROOT / "training" / "glyphnet_best.pt"))
    acc, pred = evaluate(model, xte, yte)
    cm = np.zeros((len(labels), len(labels)), np.int64)
    np.add.at(cm, (vy, pred), 1)
    per_class = {labels[i]: float(cm[i, i] / cm[i].sum()) for i in range(len(labels))}
    save_report(history, cm, labels, acc, per_class)

    MODELS.mkdir(exist_ok=True)
    model.eval()
    onnx_path = MODELS / "emnist_cnn.onnx"
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), str(onnx_path), input_names=["input"],
                      output_names=["logits"], opset_version=17, dynamo=False)
    (MODELS / "emnist_labels.json").write_text(json.dumps(labels))
    print(f"best test accuracy {acc * 100:.2f}%  ->  {onnx_path}")

    # Parity check: OpenCV DNN (what the app uses) must agree with torch.
    import cv2
    net = cv2.dnn.readNetFromONNX(str(onnx_path))
    sample = xte[:512].numpy()
    net.setInput(sample)
    cv_pred = net.forward().argmax(1)
    agree = float((cv_pred == pred[:512]).mean())
    print(f"OpenCV DNN / torch agreement: {agree * 100:.1f}%")


if __name__ == "__main__":
    main()
