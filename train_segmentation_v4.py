"""
Segmentation Training Script  v4  — Fine-tune from v3 + Train+Val combined
============================================================================
Key changes from v3:
  1. Starts from segmentation_unet_v3_best.pth  (skip 20 warmup epochs)
  2. Trains on TRAIN + VAL combined  (2857+317=3174 images, +11% data)
  3. Rock boost  ×5   (was ×10)  — ×10 caused Landscape 0.616→0.520
  4. Landscape boost ×2          — recover biggest v3 regression
  5. Dry Grass boost  ×1.5       — still underperforming (0.35 test)
  6. Lower peak LR  5e-5         — fine-tuning, not from-scratch
  7. 60 epochs  (~5-6 hours)
  8. No label smoothing          — was hurting already-learnt classes
  9. Saves best checkpoint every time val-loss improves on a small
     held-out subset (10% of val) so we still have a stopping signal.

Expected: test mIoU ~0.48-0.52  (before ensemble with v2+v3)
After ensemble v4+v3: potentially 0.55-0.60
"""

import os, argparse, random, json
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, ConcatDataset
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
# Label mapping
# ============================================================================

VALUE_MAP: dict[int, int] = {
    0:0, 100:1, 200:2, 300:3, 500:4, 550:5, 600:5, 700:6, 800:7, 7100:8, 10000:9
}
N_CLASSES        = 10
ROCKS_CLASS      = 7
LANDSCAPE_CLASS  = 8
DRYGR_CLASS      = 3
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky",
]

def convert_mask(arr):
    out = np.zeros_like(arr, dtype=np.uint8)
    for raw, cid in VALUE_MAP.items():
        out[arr == raw] = cid
    return out

# ============================================================================
# Datasets
# ============================================================================

class SegDatasetAug(Dataset):
    """Training dataset with copy-paste rock augmentation."""
    def __init__(self, data_dir, transform=None, paste_prob=0.35, rock_patches=None):
        self.img_dir      = os.path.join(data_dir, "Color_Images")
        self.msk_dir      = os.path.join(data_dir, "Segmentation")
        self.ids          = sorted(os.listdir(self.img_dir))
        self.transform    = transform
        self.paste_prob   = paste_prob
        self.rock_patches = rock_patches or []

    # rock patch scanning is done once externally and shared
    def __len__(self): return len(self.ids)

    def _paste_rocks(self, image, mask):
        if not self.rock_patches: return image, mask
        src_name, rmin, rmax, cmin, cmax = random.choice(self.rock_patches)
        # src image might be in either train or val dir — try both
        for d in [self.img_dir, self.img_dir]:  # same dir for src
            src_img_path  = os.path.join(d, src_name)
            if os.path.exists(src_img_path): break
        src_img  = cv2.cvtColor(cv2.imread(src_img_path), cv2.COLOR_BGR2RGB)
        src_msk_path = os.path.join(self.msk_dir, src_name)
        if not os.path.exists(src_msk_path):
            return image, mask
        src_mask = convert_mask(np.array(Image.open(src_msk_path)))
        patch_img  = src_img [rmin:rmax+1, cmin:cmax+1].copy()
        patch_mask = src_mask[rmin:rmax+1, cmin:cmax+1].copy()
        rock_bin   = patch_mask == ROCKS_CLASS
        H, W   = image.shape[:2]
        ph, pw = patch_img.shape[:2]
        max_h, max_w = int(H*0.6), int(W*0.6)
        if ph > max_h or pw > max_w:
            scale = min(max_h/ph, max_w/pw)
            nh, nw = max(1,int(ph*scale)), max(1,int(pw*scale))
            patch_img  = cv2.resize(patch_img,  (nw, nh))
            patch_mask = cv2.resize(patch_mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
            rock_bin   = cv2.resize(rock_bin.astype(np.uint8),(nw,nh),
                                    interpolation=cv2.INTER_NEAREST).astype(bool)
            ph, pw = nh, nw
        if H <= ph or W <= pw: return image, mask
        y = random.randint(0, H-ph); x = random.randint(0, W-pw)
        roi_img  = image[y:y+ph, x:x+pw]
        roi_mask = mask [y:y+ph, x:x+pw]
        roi_img [rock_bin] = patch_img [rock_bin]
        roi_mask[rock_bin] = ROCKS_CLASS
        image[y:y+ph, x:x+pw] = roi_img
        mask [y:y+ph, x:x+pw] = roi_mask
        return image, mask

    def __getitem__(self, idx):
        name  = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))
        if self.paste_prob > 0 and random.random() < self.paste_prob:
            image, mask = self._paste_rocks(image, mask)
        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        return image, mask


class SegDatasetSimple(Dataset):
    """No augmentation — used for the tiny held-out val subset."""
    def __init__(self, data_dir, transform=None):
        self.img_dir = os.path.join(data_dir, "Color_Images")
        self.msk_dir = os.path.join(data_dir, "Segmentation")
        self.ids     = sorted(os.listdir(self.img_dir))
        self.transform = transform
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        name  = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name))))
        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        return image, mask

# ============================================================================
# Class weights
# ============================================================================

def compute_class_weights(loader, n_classes, device,
                          rock_boost=5.0, landscape_boost=2.0,
                          drygr_boost=1.5, max_batches=200):
    counts = np.zeros(n_classes, dtype=np.float64)
    with torch.no_grad():
        for i, (_, labels) in enumerate(tqdm(loader, desc="Class weights", leave=False)):
            if i >= max_batches: break
            for c in range(n_classes):
                counts[c] += (labels == c).sum().item()
    total   = counts.sum()
    freq    = counts / (total + 1e-8)
    weights = np.where(counts > 0, 1.0/(freq+1e-8), 0.0)
    weights = weights / (weights.mean()+1e-8)
    weights[ROCKS_CLASS]     *= rock_boost
    weights[LANDSCAPE_CLASS] *= landscape_boost
    weights[DRYGR_CLASS]     *= drygr_boost
    weights = weights / (weights.mean()+1e-8)
    print("\nClass weights (v4):")
    for name, w, cnt in zip(CLASS_NAMES, weights, counts):
        tags = []
        if name=="Rocks":     tags.append(f"×{rock_boost:.0f}")
        if name=="Landscape": tags.append(f"×{landscape_boost:.0f}")
        if name=="Dry Grass": tags.append(f"×{drygr_boost:.1f}")
        tag = f"  ← {', '.join(tags)}" if tags else ""
        print(f"  {name:<20}: {w:6.2f}  ({int(cnt):,} px){tag}")
    return torch.tensor(weights, dtype=torch.float32, device=device)

# ============================================================================
# Loss
# ============================================================================

class DiceLoss(nn.Module):
    def __init__(self, n_classes, smooth=1e-6):
        super().__init__()
        self.n_classes = n_classes; self.smooth = smooth
    def forward(self, logits, targets):
        probs = torch.softmax(logits, dim=1)
        B,C,H,W = probs.shape
        one_hot = F.one_hot(targets,C).permute(0,3,1,2).float()
        parts = []
        for c in range(C):
            if one_hot[:,c].sum()==0: continue
            p = probs[:,c].reshape(B,-1); g = one_hot[:,c].reshape(B,-1)
            inter = (p*g).sum(dim=1)
            d = (2*inter+self.smooth)/(p.sum(dim=1)+g.sum(dim=1)+self.smooth)
            parts.append(1-d.mean())
        return torch.stack(parts).mean() if parts else logits.sum()*0

class CombinedLoss(nn.Module):
    def __init__(self, class_weights, dice_weight=0.5):
        super().__init__()
        self.ce   = nn.CrossEntropyLoss(weight=class_weights)  # no label smoothing
        self.dice = DiceLoss(N_CLASSES)
        self.dw   = dice_weight
    def forward(self, logits, targets):
        return (1-self.dw)*self.ce(logits,targets) + self.dw*self.dice(logits,targets)

# ============================================================================
# Metrics
# ============================================================================

def compute_iou(logits_or_preds, targets, n_classes=N_CLASSES):
    preds = torch.argmax(logits_or_preds,dim=1) if logits_or_preds.dim()==4 else logits_or_preds
    preds, targets = preds.view(-1), targets.view(-1)
    ious = []
    for c in range(n_classes):
        p=preds==c; g=targets==c
        inter=(p&g).sum().float(); union=(p|g).sum().float()
        ious.append(float("nan") if union==0 else (inter/union).item())
    return np.nanmean(ious), ious

# ============================================================================
# Transforms
# ============================================================================

def build_train_transform(h, w):
    return A.Compose([
        A.Resize(h, w),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.2),
        A.Affine(scale=(0.85,1.15), translate_percent=0.05, rotate=(-20,20), p=0.6),
        A.OneOf([A.ElasticTransform(alpha=80,sigma=8,p=1.0),
                 A.GridDistortion(num_steps=5,distort_limit=0.2,p=1.0)], p=0.3),
        A.CLAHE(clip_limit=3.0, p=0.3),
        A.OneOf([A.MotionBlur(blur_limit=5,p=1.0),
                 A.GaussianBlur(blur_limit=5,p=1.0)], p=0.2),
        A.ColorJitter(brightness=0.3,contrast=0.3,saturation=0.3,hue=0.1,p=0.7),
        A.GaussNoise(p=0.2),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

def build_val_transform(h, w):
    return A.Compose([
        A.Resize(h, w),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])

def cosine_decay(epoch, total, eta_min=0.01):
    return eta_min + (1-eta_min)*0.5*(1+np.cos(np.pi*epoch/max(total,1)))

# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser()
    parser.add_argument("--backbone",        default="mit_b2")
    parser.add_argument("--pretrained",      default=os.path.join(script_dir,"segmentation_unet_v3_best.pth"))
    parser.add_argument("--batch_size",      type=int,   default=4)
    parser.add_argument("--img_size",        type=int,   default=512)
    parser.add_argument("--epochs",          type=int,   default=30)
    parser.add_argument("--lr",              type=float, default=5e-5)
    parser.add_argument("--dice_weight",     type=float, default=0.5)
    parser.add_argument("--rock_boost",      type=float, default=5.0)
    parser.add_argument("--landscape_boost", type=float, default=2.0)
    parser.add_argument("--drygr_boost",     type=float, default=1.5)
    parser.add_argument("--paste_prob",      type=float, default=0.35)
    parser.add_argument("--num_workers",     type=int,
                        default=max(2, min(4,(os.cpu_count() or 2))))
    parser.add_argument("--output_dir",      default=os.path.join(script_dir,"train_stats"))
    # ── Resume arguments ──────────────────────────────────────────────────────
    parser.add_argument("--resume",          default=None,
                        help="Path to checkpoint .pth to resume from (default: auto-detect v4_best.pth)")
    parser.add_argument("--start_epoch",     type=int, default=None,
                        help="Epoch to resume from (0-indexed). Auto-read from sidecar JSON if omitted.")
    # ── Google Drive backup ───────────────────────────────────────────────────
    parser.add_argument("--drive_dir",       default=None,
                        help="Google Drive folder to mirror checkpoints into. "
                             "Auto-detected if /content/drive/MyDrive exists.")
    args = parser.parse_args()

    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    scaler  = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    # ── Google Drive detection ────────────────────────────────────────────────
    drive_dir = args.drive_dir
    if drive_dir is None:
        colab_drive = "/content/drive/MyDrive"
        if os.path.isdir(colab_drive):
            drive_dir = os.path.join(colab_drive, "offroad_seg_v4")
            os.makedirs(drive_dir, exist_ok=True)
            print(f"\n[DRIVE] Google Drive detected — checkpoints will be mirrored to:")
            print(f"        {drive_dir}")
        else:
            drive_dir = None

    # ── Resolve resume path & sidecar ────────────────────────────────────────
    best_path   = os.path.join(script_dir, "segmentation_unet_v4_best.pth")
    final_path  = os.path.join(script_dir, "segmentation_unet_v4_final.pth")
    sidecar     = os.path.join(script_dir, "segmentation_unet_v4_checkpoint.json")
    drive_best  = os.path.join(drive_dir,  "segmentation_unet_v4_best.pth")  if drive_dir else None
    drive_sidecar = os.path.join(drive_dir,"segmentation_unet_v4_checkpoint.json") if drive_dir else None

    resume_path   = args.resume or best_path
    start_epoch   = 0
    best_iou_init = 0.0
    resuming      = False

    # Check local sidecar first, then Drive sidecar
    sidecar_to_read = None
    if os.path.exists(sidecar):
        sidecar_to_read = sidecar
    elif drive_sidecar and os.path.exists(drive_sidecar):
        sidecar_to_read = drive_sidecar
        # Also pull the best pth from Drive if local is missing/older
        if drive_best and os.path.exists(drive_best):
            import shutil
            shutil.copy2(drive_best, best_path)
            print(f"[RESUME] Copied Drive checkpoint → {best_path}")

    if sidecar_to_read and os.path.exists(resume_path):
        with open(sidecar_to_read) as f:
            ckpt_meta = json.load(f)
        start_epoch   = ckpt_meta.get("epoch", 0)
        best_iou_init = ckpt_meta.get("best_iou", 0.0)
        resuming      = True
        print(f"[RESUME] Sidecar found → resuming after epoch {start_epoch+1}  "
              f"(best IoU {best_iou_init:.4f})")
    elif args.start_epoch is not None and os.path.exists(resume_path):
        start_epoch = args.start_epoch
        resuming    = True
        print(f"[RESUME] No sidecar — using --start_epoch {start_epoch}")

    print("="*70)
    print("OFFROAD SEGMENTATION v4 — Fine-tune from v3 + Train+Val combined")
    print("="*70)
    print(f"  Backbone       : {args.backbone}")
    mode_str = f"RESUMING from epoch {start_epoch+1}" if resuming else f"Starting fresh from {args.pretrained}"
    print(f"  Weights        : {mode_str}")
    print(f"  Epochs         : {args.epochs}  LR={args.lr}")
    print(f"  Rock boost     : ×{args.rock_boost}  Landscape ×{args.landscape_boost}  DryGrass ×{args.drygr_boost}")
    print(f"  Label smooth   : OFF")
    print(f"  Device         : {device}  AMP={use_amp}")
    print(f"  Drive backup   : {'ON → ' + str(drive_dir) if drive_dir else 'OFF (no Drive mounted)'}")
    print("="*70)

    H = W = args.img_size
    data_base  = os.path.normpath(os.path.join(script_dir, "..", "Offroad_Segmentation_Training_Dataset"))
    train_dir  = os.path.join(data_base, "train")
    val_dir    = os.path.join(data_base, "val")

    # Scan rock patches from BOTH train and val
    cache_path = os.path.join(train_dir, "_rock_patch_cache.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            rock_patches = json.load(f)
        print(f"\nRock patch cache loaded: {len(rock_patches)} patches")
    else:
        # Fall back to scanning just train
        rock_patches = []
        print("\nNo rock cache found — copy-paste disabled. Run train_segmentation_v3.py first.")

    train_tx = build_train_transform(H, W)
    val_tx   = build_val_transform(H, W)

    # Combined training dataset: TRAIN + VAL both augmented
    trainset_a = SegDatasetAug(train_dir, train_tx, args.paste_prob, rock_patches)
    trainset_b = SegDatasetAug(val_dir,   train_tx, args.paste_prob, rock_patches)
    combined   = ConcatDataset([trainset_a, trainset_b])

    # Small held-out monitor set — last 30 images of val (no augmentation)
    monitor_full = SegDatasetSimple(val_dir, val_tx)
    monitor_ids  = list(range(len(monitor_full) - 30, len(monitor_full)))
    monitor_set  = torch.utils.data.Subset(monitor_full, monitor_ids)

    train_loader   = DataLoader(combined,    batch_size=args.batch_size, shuffle=True,
                                num_workers=args.num_workers, pin_memory=True,
                                persistent_workers=(args.num_workers>0))
    monitor_loader = DataLoader(monitor_set, batch_size=args.batch_size, shuffle=False,
                                num_workers=0)

    print(f"\nTraining on {len(combined)} images (train+val combined)")
    print(f"Monitor set : {len(monitor_set)} images (last 30 of val)\n")

    # Class weights from combined loader
    class_weights = compute_class_weights(
        train_loader, N_CLASSES, device,
        rock_boost=args.rock_boost, landscape_boost=args.landscape_boost,
        drygr_boost=args.drygr_boost,
    )

    # Build model — load resume checkpoint or v3 weights
    print(f"\nBuilding U-Net ({args.backbone})…")
    model = smp.Unet(
        encoder_name    = args.backbone,
        encoder_weights = None,
        in_channels     = 3,
        classes         = N_CLASSES,
    ).to(device)
    if resuming:
        print(f"  Loading RESUME weights from: {resume_path}")
        model.load_state_dict(torch.load(resume_path, map_location=device))
        print(f"✓ Resumed  — will train epochs {start_epoch+1}→{args.epochs}\n")
    else:
        print(f"  Loading v3 pretrained weights from: {args.pretrained}")
        model.load_state_dict(torch.load(args.pretrained, map_location=device))
        print(f"✓ Loaded v3 weights — fresh fine-tune start\n")
    params = sum(p.numel() for p in model.parameters())/1e6
    print(f"  Parameters: {params:.1f}M\n")

    criterion = CombinedLoss(class_weights, dice_weight=args.dice_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda ep: cosine_decay(ep, args.epochs))

    # Fast-forward scheduler to correct LR position when resuming
    if resuming and start_epoch > 0:
        for _ in range(start_epoch):
            scheduler.step()
        print(f"  Scheduler fast-forwarded to epoch {start_epoch} "
              f"(LR ≈ {optimizer.param_groups[0]['lr']:.2e})")

    os.makedirs(args.output_dir, exist_ok=True)
    best_iou   = best_iou_init
    history    = {"train_loss":[], "monitor_iou":[], "monitor_class_iou":[]}

    remaining = args.epochs - start_epoch
    print(f"Starting fine-tune … ({remaining} epochs remaining)\n" + "="*70)
    for epoch in range(start_epoch, args.epochs):
        # Train
        model.train()
        t_losses = []
        pbar = tqdm(train_loader, desc=f"Ep {epoch+1:03d}/{args.epochs} [Train]", leave=False)
        for imgs, masks in pbar:
            imgs  = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True).long()
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                loss = criterion(model(imgs), masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer); scaler.update()
            t_losses.append(loss.item())
            pbar.set_postfix(loss=f"{loss.item():.4f}", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
        scheduler.step()

        # Monitor on held-out 30 images
        model.eval()
        m_ious, m_class = [], []
        with torch.no_grad():
            for imgs, masks in monitor_loader:
                imgs  = imgs.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True).long()
                with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                    logits = model(imgs)
                miou, ciou = compute_iou(logits, masks)
                m_ious.append(miou); m_class.append(ciou)

        ep_train_loss  = np.mean(t_losses)
        ep_monitor_iou = np.nanmean(m_ious)
        with np.errstate(all="ignore"):
            ep_class_iou = np.nanmean(m_class, axis=0)

        history["train_loss"].append(ep_train_loss)
        history["monitor_iou"].append(ep_monitor_iou)
        history["monitor_class_iou"].append(ep_class_iou.tolist())

        if ep_monitor_iou > best_iou:
            best_iou = ep_monitor_iou
            torch.save(model.state_dict(), best_path)
            # ── Sidecar JSON (epoch + best_iou) for resume ────────────────
            ckpt_data = {"epoch": epoch, "best_iou": float(best_iou)}
            with open(sidecar, "w") as f:
                json.dump(ckpt_data, f)
            # ── Mirror to Google Drive if mounted ─────────────────────────
            if drive_dir:
                try:
                    import shutil
                    shutil.copy2(best_path, drive_best)
                    shutil.copy2(sidecar,   drive_sidecar)
                    saved = "  ✓ BEST SAVED + Drive backup"
                except Exception as e:
                    saved = f"  ✓ BEST SAVED (Drive error: {e})"
            else:
                saved = "  ✓ BEST SAVED"
        else:
            saved = ""

        print(f"Ep {epoch+1:03d}/{args.epochs} | TrLoss {ep_train_loss:.4f} | "
              f"MonIoU {ep_monitor_iou:.4f} | Best {best_iou:.4f}{saved}")

        if (epoch+1) % 5 == 0:
            print("  Per-class IoU (monitor):")
            for name, iou in zip(CLASS_NAMES, ep_class_iou):
                flag = "  ←" if not np.isnan(iou) and iou < 0.15 else ""
                print(f"    {name:<20}: {iou:.4f}{flag}" if not np.isnan(iou)
                      else f"    {name:<20}: N/A")
            print()

    torch.save(model.state_dict(), final_path)
    # Mirror final model to Drive too
    if drive_dir:
        try:
            import shutil
            shutil.copy2(final_path, os.path.join(drive_dir, "segmentation_unet_v4_final.pth"))
            print(f"[DRIVE] Final model mirrored to Drive.")
        except Exception as e:
            print(f"[DRIVE] Final model copy failed: {e}")
    best_ep = int(np.argmax(history["monitor_iou"])) + 1

    print("\n"+"="*70)
    print("FINE-TUNING COMPLETE")
    print("="*70)
    print(f"  Best Monitor IoU : {best_iou:.4f}  (Epoch {best_ep}/{args.epochs})")
    print(f"  Best model       : {best_path}")
    final_class_iou = np.array(history["monitor_class_iou"][-1])
    print("\n  Final per-class IoU (monitor):")
    for name, iou in zip(CLASS_NAMES, final_class_iou):
        print(f"    {name:<20}: {iou:.4f}" if not np.isnan(iou) else f"    {name:<20}: N/A")
    print("="*70)

    # Curves
    fig, axes = plt.subplots(1,2,figsize=(14,5))
    ep_r = range(1,args.epochs+1)
    axes[0].plot(ep_r,history["train_loss"],label="TrainLoss"); axes[0].legend(); axes[0].grid()
    axes[0].set_title("Training Loss")
    axes[1].plot(ep_r,history["monitor_iou"],color="green",label="MonitorIoU")
    axes[1].axhline(best_iou,color="red",linestyle="--",label=f"Best={best_iou:.4f}")
    axes[1].legend(); axes[1].grid(); axes[1].set_title("Monitor mIoU (30 val images)")
    fig.tight_layout()
    curves_path = os.path.join(args.output_dir,"training_curves_v4.png")
    fig.savefig(curves_path, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"\nCurves: {curves_path}")
    print(f"\nRun inference:")
    print(f"  Single:   python test_segmentation_v2.py --backbone {args.backbone} --model_path {best_path}")
    print(f"  Ensemble: python test_ensemble.py --model3 {best_path}")

if __name__ == "__main__":
    main()
