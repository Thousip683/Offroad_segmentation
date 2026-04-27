"""
Segmentation Training Script  v2
================================================
Key improvements over previous version:
  1. FIXED label mapping  — value 600 (Ground Clutter variant) now mapped correctly
  2. Combined CE + Dice loss  — dramatically helps rare classes (Logs, G.Clutter)
  3. Stronger backbone choices  — resnet50 / efficientnet-b4 / mit_b2
  4. Gradient clipping  — prevents exploding gradients
  5. Warm-up + Cosine-Anneal LR schedule
  6. Label smoothing on CE  — improves generalisation
  7. Heavier augmentation  — Elastic, Grid-Distort, CLAHE, Blur
  8. Proper ignore index  — classes absent from a batch don't skew IoU
"""

import os, argparse
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import cv2
import segmentation_models_pytorch as smp
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================================================================
# Label mapping  — FIXED: value 600 added as Ground Clutter variant
# ============================================================================

# Raw 16-bit pixel value → class index
VALUE_MAP: dict[int, int] = {
    0:     0,   # Background      (absent in most images — mapped but rare)
    100:   1,   # Trees
    200:   2,   # Lush Bushes
    300:   3,   # Dry Grass
    500:   4,   # Dry Bushes
    550:   5,   # Ground Clutter
    600:   5,   # Ground Clutter variant  ← WAS MISSING — caused label corruption
    700:   6,   # Logs
    800:   7,   # Rocks
    7100:  8,   # Landscape
    10000: 9,   # Sky
}

N_CLASSES   = 10
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky",
]

# ============================================================================
# Dataset
# ============================================================================

def convert_mask(arr: np.ndarray) -> np.ndarray:
    """Map raw uint16 pixel values → class IDs (uint8)."""
    out = np.zeros_like(arr, dtype=np.uint8)
    for raw, cid in VALUE_MAP.items():
        out[arr == raw] = cid
    return out


class SegDataset(Dataset):
    def __init__(self, data_dir: str, transform=None):
        self.img_dir  = os.path.join(data_dir, "Color_Images")
        self.msk_dir  = os.path.join(data_dir, "Segmentation")
        self.ids      = sorted(os.listdir(self.img_dir))
        self.transform = transform

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))
        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask  = aug["mask"]
        return image, mask

# ============================================================================
# Compute class weights from a loader (cached after first call)
# ============================================================================

def compute_class_weights(loader, n_classes: int, device, max_batches: int = 200):
    counts = np.zeros(n_classes, dtype=np.float64)
    with torch.no_grad():
        for i, (_, labels) in enumerate(tqdm(loader, desc="Computing class weights", leave=False)):
            if i >= max_batches:
                break
            for c in range(n_classes):
                counts[c] += (labels == c).sum().item()
    total = counts.sum()
    freq  = counts / (total + 1e-8)
    # Effective number weighting (β = 0.9999)
    beta   = 0.9999
    eff_n  = (1.0 - beta**counts) / (1.0 - beta + 1e-8)
    weights = np.where(counts > 0, 1.0 / (eff_n + 1e-8), 0.0)
    weights = weights / (weights.mean() + 1e-8)
    print("\nClass weights:")
    for name, w, cnt in zip(CLASS_NAMES, weights, counts):
        absent = "  ← ABSENT in sample" if cnt == 0 else ""
        print(f"  {name:<20}: {w:7.2f}  (pixels={int(cnt):,}){absent}")
    return torch.tensor(weights, dtype=torch.float32, device=device)

# ============================================================================
# Losses
# ============================================================================

class DiceLoss(nn.Module):
    """Soft Dice loss averaged over present classes."""
    def __init__(self, n_classes: int, smooth: float = 1e-6, ignore_absent: bool = True):
        super().__init__()
        self.n_classes     = n_classes
        self.smooth        = smooth
        self.ignore_absent = ignore_absent

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)                        # (B, C, H, W)
        B, C, H, W = probs.shape
        one_hot = F.one_hot(targets, C).permute(0, 3, 1, 2).float()# (B, C, H, W)
        dice_per_class = []
        for c in range(C):
            if self.ignore_absent and one_hot[:, c].sum() == 0:
                continue
            p = probs[:, c].reshape(B, -1)
            g = one_hot[:, c].reshape(B, -1)
            inter = (p * g).sum(dim=1)
            d     = (2 * inter + self.smooth) / (p.sum(dim=1) + g.sum(dim=1) + self.smooth)
            dice_per_class.append(1 - d.mean())
        return torch.stack(dice_per_class).mean() if dice_per_class else logits.sum() * 0


class CombinedLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, dice_weight: float = 0.5,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        self.dice = DiceLoss(n_classes=N_CLASSES)
        self.dw   = dice_weight

    def forward(self, logits, targets):
        return (1 - self.dw) * self.ce(logits, targets) + self.dw * self.dice(logits, targets)

# ============================================================================
# IoU metric
# ============================================================================

def compute_iou(logits_or_preds: torch.Tensor, targets: torch.Tensor,
                n_classes: int = N_CLASSES):
    preds = torch.argmax(logits_or_preds, dim=1) if logits_or_preds.dim() == 4 else logits_or_preds
    preds, targets = preds.view(-1), targets.view(-1)
    ious = []
    for c in range(n_classes):
        p = preds == c
        g = targets == c
        inter = (p & g).sum().float()
        union = (p | g).sum().float()
        if union == 0:
            ious.append(float("nan"))
        else:
            ious.append((inter / union).item())
    return np.nanmean(ious), ious

# ============================================================================
# Transforms
# ============================================================================

def build_train_transform(h: int, w: int) -> A.Compose:
    return A.Compose([
        A.Resize(h, w),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.15, rotate_limit=20, p=0.6),
        A.OneOf([
            A.ElasticTransform(alpha=80, sigma=8, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=1.0),
        ], p=0.3),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.2),
        A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.25, hue=0.1, p=0.7),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def build_val_transform(h: int, w: int) -> A.Compose:
    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])

# ============================================================================
# LR schedule helpers
# ============================================================================

def warmup_cosine_lambda(epoch: int, warmup: int, total: int, eta_min_ratio: float = 0.01):
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(total - warmup, 1)
    return eta_min_ratio + (1 - eta_min_ratio) * 0.5 * (1 + np.cos(np.pi * progress))

# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Offroad Segmentation v2 Training")
    parser.add_argument("--backbone",    default="resnet50",
                        help="SMP encoder name (resnet50 | efficientnet-b4 | mit_b2 | resnet34)")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--img_size",    type=int, default=512)
    parser.add_argument("--epochs",      type=int, default=50)
    parser.add_argument("--lr",          type=float, default=2e-4)
    parser.add_argument("--dice_weight", type=float, default=0.5,
                        help="Weight of Dice loss in combined loss (0=pure CE, 1=pure Dice)")
    parser.add_argument("--warmup",      type=int, default=3,
                        help="LR warm-up epochs")
    parser.add_argument("--num_workers", type=int,
                        default=max(2, min(4, (os.cpu_count() or 2))))
    parser.add_argument("--output_dir",  default=os.path.join(script_dir, "train_stats"))
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    print("=" * 70)
    print("OFFROAD SEGMENTATION v2 — TRAINING")
    print("=" * 70)
    print(f"  Backbone   : {args.backbone}")
    print(f"  Image size : {args.img_size}×{args.img_size}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  Epochs     : {args.epochs}  (warm-up {args.warmup})")
    print(f"  LR         : {args.lr}")
    print(f"  Dice weight: {args.dice_weight}")
    print(f"  Device     : {device}  AMP={use_amp}")
    print(f"  VALUE MAP  : 600→ Ground Clutter  (BUG FIX applied)")
    print("=" * 70)

    H = W = args.img_size
    train_dir = os.path.normpath(os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "train"))
    val_dir   = os.path.normpath(os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "val"))

    trainset = SegDataset(train_dir, build_train_transform(H, W))
    valset   = SegDataset(val_dir,   build_val_transform(H, W))

    train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=(args.num_workers > 0))
    val_loader   = DataLoader(valset,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=(args.num_workers > 0))

    print(f"\nTrain: {len(trainset)} images   |   Val: {len(valset)} images\n")

    # Class weights
    class_weights = compute_class_weights(train_loader, N_CLASSES, device, max_batches=150)

    # Model
    print(f"\nLoading U-Net with {args.backbone} backbone (ImageNet pretrained)...")
    model = smp.Unet(
        encoder_name    = args.backbone,
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = N_CLASSES,
        decoder_attention_type = "scse",   # Squeeze-and-Excitation on decoder
    ).to(device)
    print("✓ Model ready\n")

    # Loss, optimizer, scheduler
    criterion = CombinedLoss(class_weights, dice_weight=args.dice_weight, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: warmup_cosine_lambda(ep, args.warmup, args.epochs)
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_iou    = 0.0
    best_path   = os.path.join(script_dir, "segmentation_unet_v2_best.pth")
    final_path  = os.path.join(script_dir, "segmentation_unet_v2_final.pth")

    history = {k: [] for k in ("train_loss", "val_loss", "val_iou", "val_class_iou")}

    print("Starting training …\n" + "=" * 70)
    for epoch in range(args.epochs):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        t_losses = []
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:03d}/{args.epochs} [Train]", leave=False)
        for imgs, masks in pbar:
            imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                logits = model(imgs)
                loss   = criterion(logits, masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            t_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")

        scheduler.step()

        # ── Validation ───────────────────────────────────────────────────────
        model.eval()
        v_losses, v_ious, v_class = [], [], []
        with torch.no_grad():
            for imgs, masks in tqdm(val_loader, desc=f"Epoch {epoch+1:03d}/{args.epochs} [Val]", leave=False):
                imgs, masks = imgs.to(device, non_blocking=True), masks.to(device, non_blocking=True).long()
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(imgs)
                    loss   = criterion(logits, masks)
                v_losses.append(loss.item())
                miou, ciou = compute_iou(logits, masks)
                v_ious.append(miou)
                v_class.append(ciou)

        epoch_train_loss = np.mean(t_losses)
        epoch_val_loss   = np.mean(v_losses)
        epoch_val_iou    = np.nanmean(v_ious)
        epoch_class_iou  = np.nanmean(v_class, axis=0)

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_iou"].append(epoch_val_iou)
        history["val_class_iou"].append(epoch_class_iou.tolist())

        # Save best
        if epoch_val_iou > best_iou:
            best_iou = epoch_val_iou
            torch.save(model.state_dict(), best_path)
            saved_marker = "  ✓ BEST SAVED"
        else:
            saved_marker = ""

        print(
            f"Ep {epoch+1:03d}/{args.epochs} | "
            f"TrLoss {epoch_train_loss:.4f} | "
            f"VaLoss {epoch_val_loss:.4f} | "
            f"ValIoU {epoch_val_iou:.4f} | "
            f"Best {best_iou:.4f}{saved_marker}"
        )

        # Per-class printout every 5 epochs
        if (epoch + 1) % 5 == 0:
            print("  Per-class IoU:")
            for name, iou in zip(CLASS_NAMES, epoch_class_iou):
                flag = "  ←" if not np.isnan(iou) and iou < 0.10 else ""
                print(f"    {name:<20}: {iou:.4f}{flag}" if not np.isnan(iou) else f"    {name:<20}: N/A")

    # Save final model
    torch.save(model.state_dict(), final_path)

    # ── Summary ──────────────────────────────────────────────────────────────
    best_ep = int(np.argmax(history["val_iou"])) + 1
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Best Val IoU : {best_iou:.4f}  (Epoch {best_ep})")
    print(f"  Best model   : {best_path}")
    print(f"  Final model  : {final_path}")

    final_class_iou = np.array(history["val_class_iou"][-1])
    print("\n  Final per-class IoU:")
    for name, iou in zip(CLASS_NAMES, final_class_iou):
        print(f"    {name:<20}: {iou:.4f}" if not np.isnan(iou) else f"    {name:<20}: N/A")
    print("=" * 70)

    # Save metrics
    metrics_path = os.path.join(args.output_dir, "evaluation_metrics_v2.txt")
    with open(metrics_path, "w") as f:
        f.write(f"Best Val IoU : {best_iou:.4f}  (Epoch {best_ep}/{args.epochs})\n\n")
        f.write("Per-Epoch Val IoU:\n")
        for i, iou in enumerate(history["val_iou"]):
            f.write(f"  Epoch {i+1:3d}: {iou:.4f}\n")
        f.write("\nFinal per-class IoU:\n")
        for name, iou in zip(CLASS_NAMES, final_class_iou):
            f.write(f"  {name:<20}: {iou:.4f}\n" if not np.isnan(iou) else f"  {name:<20}: N/A\n")
    print(f"\nMetrics saved to {metrics_path}")

    # Save training curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep_range = range(1, args.epochs + 1)

    axes[0].plot(ep_range, history["train_loss"], label="Train")
    axes[0].plot(ep_range, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(); axes[0].grid()

    axes[1].plot(ep_range, history["val_iou"], color="green")
    axes[1].axhline(best_iou, color="red", linestyle="--", label=f"Best={best_iou:.4f}")
    axes[1].set_title("Val mIoU"); axes[1].set_xlabel("Epoch"); axes[1].legend(); axes[1].grid()

    class_iou_arr = np.array(history["val_class_iou"])    # (epochs, n_classes)
    for c, name in enumerate(CLASS_NAMES):
        axes[2].plot(ep_range, class_iou_arr[:, c], label=name)
    axes[2].set_title("Per-class IoU"); axes[2].set_xlabel("Epoch")
    axes[2].legend(fontsize=7, ncol=2); axes[2].grid()

    fig.tight_layout()
    curves_path = os.path.join(args.output_dir, "training_curves_v2.png")
    fig.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves saved to {curves_path}")


if __name__ == "__main__":
    main()
