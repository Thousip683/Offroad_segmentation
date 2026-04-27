"""
Segmentation Training Script  v3  — Maximum Performance
=========================================================
Improvements over v2:
  1. MiT-b2 (SegFormer) backbone  — Vision Transformer, best for segmentation
  2. Rock weight ×10 manual boost — fixes rocks 0.053 IoU on test
  3. Copy-paste augmentation      — paste rock patches into non-rock images
  4. 80 epochs + longer LR decay  — model still improving at epoch 50
  5. Dice weight 0.6              — more pressure on rare/small classes

Expected test IoU: ~0.50–0.60  (vs current 0.41)
"""

import os, argparse, random, json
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
# Label mapping  (same fix as v2 — value 600 included)
# ============================================================================

VALUE_MAP: dict[int, int] = {
    0:     0,
    100:   1,
    200:   2,
    300:   3,
    500:   4,
    550:   5,
    600:   5,   # Ground Clutter variant
    700:   6,
    800:   7,   # Rocks ← boosted in loss weight
    7100:  8,
    10000: 9,
}

N_CLASSES   = 10
ROCKS_CLASS = 7   # index used throughout for manual rock boost
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky",
]


def convert_mask(arr: np.ndarray) -> np.ndarray:
    out = np.zeros_like(arr, dtype=np.uint8)
    for raw, cid in VALUE_MAP.items():
        out[arr == raw] = cid
    return out

# ============================================================================
# Dataset with Copy-Paste Rock Augmentation
# ============================================================================

class SegDatasetV3(Dataset):
    """
    Extends SegDataset with copy-paste rock augmentation.
    On initialisation, scans the training folder and caches the bounding
    boxes of rock regions in a small JSON file so subsequent runs are instant.
    """
    def __init__(self, data_dir: str, transform=None, paste_prob: float = 0.45):
        self.img_dir    = os.path.join(data_dir, "Color_Images")
        self.msk_dir    = os.path.join(data_dir, "Segmentation")
        self.ids        = sorted(os.listdir(self.img_dir))
        self.transform  = transform
        self.paste_prob = paste_prob

        # Build / load rock patch index
        cache_path = os.path.join(data_dir, "_rock_patch_cache.json")
        if os.path.exists(cache_path):
            with open(cache_path) as f:
                self.rock_patches = json.load(f)   # list of [name, rmin,rmax,cmin,cmax]
            print(f"Rock patch cache loaded: {len(self.rock_patches)} patches")
        else:
            self.rock_patches = self._scan_rock_patches(cache_path)

    def _scan_rock_patches(self, cache_path: str) -> list:
        patches = []
        print("Scanning for rock patches (one-time, result cached)…")
        for name in tqdm(self.ids, desc="Scanning rocks", leave=False):
            mask_arr = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))
            rock_mask = mask_arr == ROCKS_CLASS
            if rock_mask.sum() < 500:
                continue
            rows = np.where(np.any(rock_mask, axis=1))[0]
            cols = np.where(np.any(rock_mask, axis=0))[0]
            patches.append([name, int(rows[0]), int(rows[-1]), int(cols[0]), int(cols[-1])])
        print(f"Found {len(patches)} images with rock patches")
        with open(cache_path, "w") as f:
            json.dump(patches, f)
        return patches

    def _paste_rocks(self, image: np.ndarray, mask: np.ndarray) -> tuple:
        """Sample a random rock patch and paste it onto image+mask."""
        src_name, rmin, rmax, cmin, cmax = random.choice(self.rock_patches)
        src_img  = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, src_name)), cv2.COLOR_BGR2RGB)
        src_mask = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, src_name))))

        # Crop rock region
        patch_img  = src_img [rmin:rmax+1, cmin:cmax+1].copy()
        patch_mask = src_mask[rmin:rmax+1, cmin:cmax+1].copy()
        rock_bin   = patch_mask == ROCKS_CLASS

        H, W   = image.shape[:2]
        ph, pw = patch_img.shape[:2]

        # Scale down if patch is too large (max 60% of image)
        max_h, max_w = int(H * 0.6), int(W * 0.6)
        if ph > max_h or pw > max_w:
            scale  = min(max_h / ph, max_w / pw)
            new_h, new_w = max(1, int(ph * scale)), max(1, int(pw * scale))
            patch_img  = cv2.resize(patch_img,  (new_w, new_h))
            patch_mask = cv2.resize(patch_mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
            rock_bin   = cv2.resize(rock_bin.astype(np.uint8), (new_w, new_h),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
            ph, pw = new_h, new_w

        if H <= ph or W <= pw:
            return image, mask   # patch too large for this image, skip

        # Random placement
        y = random.randint(0, H - ph)
        x = random.randint(0, W - pw)

        # Paste only rock pixels
        roi_img  = image[y:y+ph, x:x+pw]
        roi_mask = mask [y:y+ph, x:x+pw]
        roi_img [rock_bin]        = patch_img [rock_bin]
        roi_mask[rock_bin]        = ROCKS_CLASS
        image[y:y+ph, x:x+pw]    = roi_img
        mask [y:y+ph, x:x+pw]    = roi_mask

        return image, mask

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        name  = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))

        # Copy-paste augmentation (applied BEFORE albumentations)
        if self.paste_prob > 0 and self.rock_patches and random.random() < self.paste_prob:
            image, mask = self._paste_rocks(image, mask)

        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask  = aug["mask"]

        return image, mask


class SegDatasetSimple(Dataset):
    """For validation — no copy-paste."""
    def __init__(self, data_dir: str, transform=None):
        self.img_dir   = os.path.join(data_dir, "Color_Images")
        self.msk_dir   = os.path.join(data_dir, "Segmentation")
        self.ids       = sorted(os.listdir(self.img_dir))
        self.transform = transform

    def __len__(self): return len(self.ids)

    def __getitem__(self, idx):
        name  = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))
        if self.transform:
            aug   = self.transform(image=image, mask=mask)
            image = aug["image"]
            mask  = aug["mask"]
        return image, mask

# ============================================================================
# Class weights with manual rock boost
# ============================================================================

def compute_class_weights(loader, n_classes: int, device,
                          rock_boost: float = 10.0, max_batches: int = 150):
    counts = np.zeros(n_classes, dtype=np.float64)
    with torch.no_grad():
        for i, (_, labels) in enumerate(tqdm(loader, desc="Class weights", leave=False)):
            if i >= max_batches: break
            for c in range(n_classes):
                counts[c] += (labels == c).sum().item()

    # Inverse frequency weights
    total  = counts.sum()
    freq   = counts / (total + 1e-8)
    weights = np.where(counts > 0, 1.0 / (freq + 1e-8), 0.0)
    weights = weights / (weights.mean() + 1e-8)

    # Manual rock boost — key fix for test distribution mismatch
    weights[ROCKS_CLASS] *= rock_boost
    weights = weights / (weights.mean() + 1e-8)   # re-normalize

    print("\nClass weights (after rock boost):")
    for name, w, cnt in zip(CLASS_NAMES, weights, counts):
        rock_tag = f"  ← ×{rock_boost:.0f} BOOST" if name == "Rocks" else ""
        print(f"  {name:<20}: {w:7.2f}  (pixels={int(cnt):,}){rock_tag}")

    return torch.tensor(weights, dtype=torch.float32, device=device)

# ============================================================================
# Losses
# ============================================================================

class DiceLoss(nn.Module):
    def __init__(self, n_classes: int, smooth: float = 1e-6):
        super().__init__()
        self.n_classes = n_classes
        self.smooth    = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs   = torch.softmax(logits, dim=1)
        B, C, H, W = probs.shape
        one_hot = F.one_hot(targets, C).permute(0, 3, 1, 2).float()
        dice_per_class = []
        for c in range(C):
            if one_hot[:, c].sum() == 0:
                continue
            p = probs[:, c].reshape(B, -1)
            g = one_hot[:, c].reshape(B, -1)
            inter = (p * g).sum(dim=1)
            d = (2 * inter + self.smooth) / (p.sum(dim=1) + g.sum(dim=1) + self.smooth)
            dice_per_class.append(1 - d.mean())
        return torch.stack(dice_per_class).mean() if dice_per_class else logits.sum() * 0


class CombinedLoss(nn.Module):
    def __init__(self, class_weights: torch.Tensor, dice_weight: float = 0.6,
                 label_smoothing: float = 0.05):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=label_smoothing)
        self.dice = DiceLoss(n_classes=N_CLASSES)
        self.dw   = dice_weight

    def forward(self, logits, targets):
        return (1 - self.dw) * self.ce(logits, targets) + self.dw * self.dice(logits, targets)

# ============================================================================
# Metrics
# ============================================================================

def compute_iou(logits_or_preds: torch.Tensor, targets: torch.Tensor,
                n_classes: int = N_CLASSES):
    preds = torch.argmax(logits_or_preds, dim=1) if logits_or_preds.dim() == 4 else logits_or_preds
    preds, targets = preds.view(-1), targets.view(-1)
    ious = []
    for c in range(n_classes):
        p = preds == c; g = targets == c
        inter = (p & g).sum().float()
        union = (p | g).sum().float()
        ious.append(float("nan") if union == 0 else (inter / union).item())
    return np.nanmean(ious), ious

# ============================================================================
# Transforms
# ============================================================================

def build_train_transform(h: int, w: int) -> A.Compose:
    return A.Compose([
        A.Resize(h, w),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Affine(scale=(0.85, 1.15), translate_percent=0.05, rotate=(-20, 20), p=0.6),
        A.OneOf([
            A.ElasticTransform(alpha=80, sigma=8, p=1.0),
            A.GridDistortion(num_steps=5, distort_limit=0.2, p=1.0),
        ], p=0.3),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.OneOf([
            A.MotionBlur(blur_limit=5, p=1.0),
            A.GaussianBlur(blur_limit=5, p=1.0),
        ], p=0.2),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1, p=0.7),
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
# LR schedule
# ============================================================================

def warmup_cosine(epoch: int, warmup: int, total: int, eta_min: float = 0.01):
    if epoch < warmup:
        return (epoch + 1) / warmup
    progress = (epoch - warmup) / max(total - warmup, 1)
    return eta_min + (1 - eta_min) * 0.5 * (1 + np.cos(np.pi * progress))

# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Offroad Segmentation v3 — Max Performance")
    parser.add_argument("--backbone",    default="mit_b2",
                        help="Encoder name (mit_b2 recommended | mit_b1 | resnet50)")
    parser.add_argument("--batch_size",  type=int, default=4)
    parser.add_argument("--img_size",    type=int, default=512)
    parser.add_argument("--epochs",      type=int, default=80)
    parser.add_argument("--lr",          type=float, default=1e-4,
                        help="Peak LR (use 1e-4 for transformers, 2e-4 for CNN)")
    parser.add_argument("--dice_weight", type=float, default=0.6)
    parser.add_argument("--rock_boost",  type=float, default=10.0,
                        help="Multiply rock class weight by this factor")
    parser.add_argument("--paste_prob",  type=float, default=0.45,
                        help="Probability of copy-pasting a rock patch per image")
    parser.add_argument("--warmup",      type=int, default=5)
    parser.add_argument("--num_workers", type=int,
                        default=max(2, min(4, (os.cpu_count() or 2))))
    parser.add_argument("--output_dir",  default=os.path.join(script_dir, "train_stats"))
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    print("=" * 70)
    print("OFFROAD SEGMENTATION v3 — MAX PERFORMANCE")
    print("=" * 70)
    print(f"  Backbone     : {args.backbone}  (Vision Transformer)")
    print(f"  Image size   : {args.img_size}×{args.img_size}")
    print(f"  Batch size   : {args.batch_size}")
    print(f"  Epochs       : {args.epochs}  (warm-up {args.warmup})")
    print(f"  LR           : {args.lr}")
    print(f"  Dice weight  : {args.dice_weight}")
    print(f"  Rock boost   : ×{args.rock_boost}")
    print(f"  Rock paste   : p={args.paste_prob}")
    print(f"  Device       : {device}  AMP={use_amp}")
    print("=" * 70)

    H = W = args.img_size
    train_dir = os.path.normpath(os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "train"))
    val_dir   = os.path.normpath(os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset", "val"))

    trainset = SegDatasetV3(train_dir, build_train_transform(H, W), paste_prob=args.paste_prob)
    valset   = SegDatasetSimple(val_dir, build_val_transform(H, W))

    train_loader = DataLoader(trainset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=(args.num_workers > 0))
    val_loader   = DataLoader(valset,   batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=(args.num_workers > 0))

    print(f"\nTrain: {len(trainset)} images   |   Val: {len(valset)} images\n")

    # Class weights with rock boost
    class_weights = compute_class_weights(train_loader, N_CLASSES, device,
                                          rock_boost=args.rock_boost)

    # Model — MiT-b2 U-Net
    print(f"\nLoading U-Net with {args.backbone} backbone (ImageNet pretrained)…")
    model = smp.Unet(
        encoder_name    = args.backbone,
        encoder_weights = "imagenet",
        in_channels     = 3,
        classes         = N_CLASSES,
    ).to(device)
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"✓ Model ready  ({total_params:.1f}M parameters)\n")

    # Loss, optimiser, scheduler
    criterion = CombinedLoss(class_weights, dice_weight=args.dice_weight, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda ep: warmup_cosine(ep, args.warmup, args.epochs)
    )

    os.makedirs(args.output_dir, exist_ok=True)
    best_iou   = 0.0
    best_path  = os.path.join(script_dir, "segmentation_unet_v3_best.pth")
    final_path = os.path.join(script_dir, "segmentation_unet_v3_final.pth")
    history    = {k: [] for k in ("train_loss", "val_loss", "val_iou", "val_class_iou")}

    print("Starting training …\n" + "=" * 70)
    for epoch in range(args.epochs):
        # ── Train ────────────────────────────────────────────────────────────
        model.train()
        t_losses = []
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1:03d}/{args.epochs} [Train]", leave=False)
        for imgs, masks in pbar:
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).long()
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
            for imgs, masks in tqdm(val_loader, desc=f"Ep {epoch+1:03d}/{args.epochs} [Val]", leave=False):
                imgs  = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True).long()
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
        with np.errstate(all="ignore"):
            epoch_class_iou = np.nanmean(v_class, axis=0)

        history["train_loss"].append(epoch_train_loss)
        history["val_loss"].append(epoch_val_loss)
        history["val_iou"].append(epoch_val_iou)
        history["val_class_iou"].append(epoch_class_iou.tolist())

        if epoch_val_iou > best_iou:
            best_iou = epoch_val_iou
            torch.save(model.state_dict(), best_path)
            saved = "  ✓ BEST SAVED"
        else:
            saved = ""

        print(
            f"Ep {epoch+1:03d}/{args.epochs} | "
            f"TrLoss {epoch_train_loss:.4f} | "
            f"VaLoss {epoch_val_loss:.4f} | "
            f"ValIoU {epoch_val_iou:.4f} | "
            f"Best {best_iou:.4f}{saved}"
        )

        # Per-class every 5 epochs
        if (epoch + 1) % 5 == 0:
            print("  Per-class IoU:")
            for name, iou in zip(CLASS_NAMES, epoch_class_iou):
                flag = "  ←" if not np.isnan(iou) and iou < 0.15 else ""
                print(f"    {name:<20}: {iou:.4f}{flag}" if not np.isnan(iou) else f"    {name:<20}: N/A")
            print()

    # ── Save + Summary ────────────────────────────────────────────────────────
    torch.save(model.state_dict(), final_path)

    best_ep = int(np.argmax(history["val_iou"])) + 1
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE")
    print("=" * 70)
    print(f"  Best Val IoU : {best_iou:.4f}  (Epoch {best_ep}/{args.epochs})")
    print(f"  Best model   : {best_path}")

    final_class_iou = np.array(history["val_class_iou"][-1])
    print("\n  Final per-class IoU:")
    for name, iou in zip(CLASS_NAMES, final_class_iou):
        print(f"    {name:<20}: {iou:.4f}" if not np.isnan(iou) else f"    {name:<20}: N/A")
    print("=" * 70)

    # Save metrics txt
    with open(os.path.join(args.output_dir, "evaluation_metrics_v3.txt"), "w") as f:
        f.write(f"Backbone     : {args.backbone}\n")
        f.write(f"Rock boost   : x{args.rock_boost}\n")
        f.write(f"Paste prob   : {args.paste_prob}\n")
        f.write(f"Best Val IoU : {best_iou:.4f}  (Epoch {best_ep}/{args.epochs})\n\n")
        f.write("Per-Epoch Val IoU:\n")
        for i, iou in enumerate(history["val_iou"]):
            f.write(f"  Epoch {i+1:3d}: {iou:.4f}\n")
        f.write("\nFinal per-class IoU:\n")
        for name, iou in zip(CLASS_NAMES, final_class_iou):
            f.write(f"  {name:<20}: {iou:.4f}\n" if not np.isnan(iou) else f"  {name:<20}: N/A\n")

    # Save curves
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    ep = range(1, args.epochs + 1)
    axes[0].plot(ep, history["train_loss"], label="Train")
    axes[0].plot(ep, history["val_loss"],   label="Val")
    axes[0].set_title("Loss"); axes[0].legend(); axes[0].grid()

    axes[1].plot(ep, history["val_iou"], color="green")
    axes[1].axhline(best_iou, color="red", linestyle="--", label=f"Best={best_iou:.4f}")
    axes[1].set_title("Val mIoU"); axes[1].legend(); axes[1].grid()

    class_arr = np.array(history["val_class_iou"])
    for c, name in enumerate(CLASS_NAMES):
        axes[2].plot(ep, class_arr[:, c], label=name, linewidth=2 if name == "Rocks" else 1)
    axes[2].set_title("Per-class IoU (Rocks highlighted)")
    axes[2].legend(fontsize=7, ncol=2); axes[2].grid()

    fig.tight_layout()
    curves_path = os.path.join(args.output_dir, "training_curves_v3.png")
    fig.savefig(curves_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\nCurves saved to {curves_path}")
    print("\nRun inference with:")
    print(f"  python test_segmentation_v2.py --backbone {args.backbone} --model_path {best_path}")


if __name__ == "__main__":
    main()
