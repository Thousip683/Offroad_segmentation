"""
Multi-Model Ensemble Inference
================================
Supports 2–4 models with different backbones and attention types.
Uses 9-way multi-scale TTA (3 scales × 3 flips) per model.

Default: v2 + v3 + v4 + v5  (4-model ensemble)

Usage examples:
  # 4-model ensemble (best — run after both devices finish)
  python test_ensemble_multi.py

  # 3-model: v2 + v3 + v4  (if v5 not ready yet)
  python test_ensemble_multi.py --skip v5

  # 2-model: v2 + v3  (original ensemble)
  python test_ensemble_multi.py --skip v4 v5

  # Custom weights
  python test_ensemble_multi.py --weights 0.2 0.3 0.3 0.2
"""

import os, argparse
os.environ.setdefault("ALBUMENTATIONS_DISABLE_VERSION_CHECK", "1")

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
import cv2
import segmentation_models_pytorch as smp
from tqdm import tqdm

# ============================================================================
# Constants
# ============================================================================

VALUE_MAP = {0:0, 100:1, 200:2, 300:3, 500:4, 550:5, 600:5, 700:6, 800:7, 7100:8, 10000:9}
N_CLASSES   = 10
CLASS_NAMES = [
    "Background", "Trees", "Lush Bushes", "Dry Grass", "Dry Bushes",
    "Ground Clutter", "Logs", "Rocks", "Landscape", "Sky",
]
ABSENT_TEST_CLASSES  = [0, 5, 6]      # Background, GroundClutter, Logs  (Lush Bushes IS present in test)
PRESENT_TEST_CLASSES = [1, 2, 3, 4, 7, 8, 9]  # Trees, LushBushes, DryGrass, DryBushes, Rocks, Landscape, Sky

COLOR_PALETTE = np.array([
    [0,0,0],[34,139,34],[0,200,0],[210,180,140],[139,90,43],
    [128,128,0],[139,69,19],[128,128,128],[160,82,45],[135,206,235],
], dtype=np.uint8)

# Model registry — (backbone, attention_type, weight_path, default_weight)
MODELS = {
    "v2": ("resnet50",        "scse", "segmentation_unet_v2_best.pth", 0.20),
    "v3": ("mit_b2",          None,   "segmentation_unet_v3_best.pth", 0.25),
    "v4": ("mit_b2",          None,   "segmentation_unet_v4_best.pth", 0.30),
    "v5": ("efficientnet-b4", None,   "segmentation_unet_v5_best.pth", 0.25),
}


def convert_mask(arr):
    out = np.zeros_like(arr, dtype=np.uint8)
    for raw, cid in VALUE_MAP.items():
        out[arr == raw] = cid
    return out

def mask_to_color(mask):
    canvas = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for c in range(N_CLASSES):
        canvas[mask == c] = COLOR_PALETTE[c]
    return canvas

# ============================================================================
# Dataset
# ============================================================================

class InferenceDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        self.img_dir   = os.path.join(data_dir, "Color_Images")
        self.msk_dir   = os.path.join(data_dir, "Segmentation")
        self.ids       = sorted(os.listdir(self.img_dir))
        self.transform = transform
        self.has_masks = os.path.isdir(self.msk_dir)
    def __len__(self): return len(self.ids)
    def __getitem__(self, idx):
        name  = self.ids[idx]
        image = cv2.cvtColor(cv2.imread(os.path.join(self.img_dir, name)), cv2.COLOR_BGR2RGB)
        mask  = convert_mask(np.array(Image.open(os.path.join(self.msk_dir, name)))) \
                if self.has_masks else np.zeros(image.shape[:2], dtype=np.uint8)
        if self.transform:
            aug = self.transform(image=image, mask=mask)
            image, mask = aug["image"], aug["mask"]
        return image, mask, name

# ============================================================================
# Metrics
# ============================================================================

def compute_iou(preds, targets, n_classes=N_CLASSES):
    p, g = preds.view(-1), targets.view(-1)
    ious = []
    for c in range(n_classes):
        inter = ((p==c)&(g==c)).sum().float()
        union = ((p==c)|(g==c)).sum().float()
        ious.append(float("nan") if union==0 else (inter/union).item())
    return np.nanmean(ious), ious

# ============================================================================
# Multi-scale TTA
# ============================================================================

def ms_tta(model, img_tensor, device, scales=(384,512,640)):
    BASE_H, BASE_W = img_tensor.shape[1], img_tensor.shape[2]
    imgs_base = img_tensor.unsqueeze(0).to(device)
    accum = None; count = 0
    with torch.no_grad():
        for scale in scales:
            imgs_s = F.interpolate(imgs_base, size=(scale,scale),
                                   mode='bilinear', align_corners=False)
            for flip_dims in [None, [3], [2]]:
                inp   = torch.flip(imgs_s, dims=flip_dims) if flip_dims else imgs_s
                probs = torch.softmax(model(inp), dim=1)
                if flip_dims:
                    probs = torch.flip(probs, dims=flip_dims)
                probs = F.interpolate(probs, size=(BASE_H,BASE_W),
                                      mode='bilinear', align_corners=False)
                accum = probs if accum is None else accum + probs
                count += 1
    return accum / count

# ============================================================================
# Load model
# ============================================================================

def load_model(backbone, attention_type, weights_path, device):
    model = smp.Unet(
        encoder_name           = backbone,
        encoder_weights        = None,
        in_channels            = 3,
        classes                = N_CLASSES,
        decoder_attention_type = attention_type,
    )
    model.load_state_dict(torch.load(weights_path, map_location=device))
    return model.to(device).eval()

# ============================================================================
# Main
# ============================================================================

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))

    parser = argparse.ArgumentParser(description="Multi-Model Ensemble Inference")
    parser.add_argument("--skip",       nargs="*", default=[],
                        help="Models to skip, e.g. --skip v4 v5")
    parser.add_argument("--weights",    nargs="*", type=float, default=None,
                        help="Custom weights (one per active model, in order v2 v3 v4 v5)")
    parser.add_argument("--scales",     nargs="+", type=int, default=[384,512,640])
    parser.add_argument("--data_dir",   default=os.path.normpath(
                            os.path.join(script_dir, "..", "Offroad_Segmentation_testImages")))
    parser.add_argument("--output_dir", default=os.path.join(script_dir, "predictions_ensemble"))
    parser.add_argument("--img_size",   type=int, default=512)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Build active model list
    active = []
    for key, (backbone, attn, rel_path, def_w) in MODELS.items():
        if key in args.skip:
            continue
        full_path = os.path.join(script_dir, rel_path)
        if not os.path.exists(full_path):
            print(f"  ⚠  {key} ({rel_path}) not found — skipping")
            continue
        active.append((key, backbone, attn, full_path, def_w))

    if not active:
        print("ERROR: No models found!")
        return

    # Apply custom or default weights
    if args.weights and len(args.weights) == len(active):
        raw_weights = args.weights
    else:
        raw_weights = [m[4] for m in active]
    total_w = sum(raw_weights)
    norm_weights = [w/total_w for w in raw_weights]

    print("="*65)
    print(f"MULTI-MODEL ENSEMBLE  ({len(active)} models)")
    print("="*65)
    for (key, backbone, attn, path, _), nw in zip(active, norm_weights):
        attn_str = f"+{attn}" if attn else ""
        print(f"  {key}  {backbone}{attn_str:<10}  weight={nw:.3f}  {os.path.basename(path)}")
    print(f"\n  TTA scales : {args.scales} × 3 flips = {len(args.scales)*3} passes/model")
    print(f"  Total fwd  : {len(args.scales)*3*len(active)} passes per image")
    print(f"  Absent masked: {[CLASS_NAMES[c] for c in ABSENT_TEST_CLASSES]}")
    print("="*65)

    # Load models
    models_loaded = []
    for key, backbone, attn, path, _ in active:
        print(f"\nLoading {key} ({backbone})…")
        m = load_model(backbone, attn, path, device)
        models_loaded.append(m)
        print(f"✓ {key} loaded")

    # Dataset
    transform = A.Compose([
        A.Resize(args.img_size, args.img_size),
        A.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ToTensorV2(),
    ])
    dataset = InferenceDataset(args.data_dir, transform)
    loader  = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    print(f"\nDataset: {len(dataset)} images\n")

    # Output
    masks_dir = os.path.join(args.output_dir, "masks")
    color_dir = os.path.join(args.output_dir, "masks_color")
    os.makedirs(masks_dir, exist_ok=True)
    os.makedirs(color_dir, exist_ok=True)

    iou_scores, class_scores = [], []

    pbar = tqdm(loader, desc="Ensemble", unit="img")
    for imgs, gt_masks, names in pbar:
        gt_masks = gt_masks.to(device).long()

        # Weighted sum of TTA probabilities across all models
        ensemble_probs = None
        for model, nw in zip(models_loaded, norm_weights):
            probs = ms_tta(model, imgs[0], device, scales=args.scales)
            ensemble_probs = nw*probs if ensemble_probs is None else ensemble_probs + nw*probs

        # Mask absent classes
        for c in ABSENT_TEST_CLASSES:
            ensemble_probs[:, c, :, :] = 0.0

        preds = torch.argmax(ensemble_probs, dim=1)

        miou, ciou = compute_iou(preds, gt_masks)
        iou_scores.append(miou); class_scores.append(ciou)

        base    = os.path.splitext(names[0])[0]
        pred_np = preds[0].cpu().numpy().astype(np.uint8)
        Image.fromarray(pred_np).save(os.path.join(masks_dir, f"{base}_pred.png"))
        cv2.imwrite(os.path.join(color_dir, f"{base}_pred_color.png"),
                    cv2.cvtColor(mask_to_color(pred_np), cv2.COLOR_RGB2BGR))
        pbar.set_postfix(mIoU=f"{miou:.3f}")

    # Results
    mean_iou = np.nanmean(iou_scores)
    with np.errstate(all="ignore"):
        avg_class_iou = np.nanmean(class_scores, axis=0)
    present_miou = float(np.nanmean([avg_class_iou[c] for c in PRESENT_TEST_CLASSES]))

    model_names = "+".join(m[0] for m in active)
    print(f"\n{'='*65}")
    print(f"RESULTS  [{model_names}  ensemble]")
    print(f"{'='*65}")
    print(f"  Mean IoU (all 10 classes)    : {mean_iou:.4f}")
    print(f"  Mean IoU (present 6 classes) : {present_miou:.4f}  ← honest score")
    print(f"\n  Per-Class IoU:")
    for i, (name, iou) in enumerate(zip(CLASS_NAMES, avg_class_iou)):
        absent = "  [absent]" if i in ABSENT_TEST_CLASSES else ""
        if np.isnan(iou):
            print(f"    {name:<20}: N/A{absent}")
        else:
            bar = "█"*int(iou*30)
            print(f"    {name:<20}: {iou:.4f}  {bar}{absent}")
    print(f"{'='*65}")

    results_path = os.path.join(args.output_dir, "results.txt")
    with open(results_path, "w") as f:
        f.write(f"Ensemble : {model_names}\n")
        f.write(f"Weights  : {dict(zip([m[0] for m in active], norm_weights))}\n")
        f.write(f"Scales   : {args.scales}\n\n")
        f.write(f"Mean IoU (all 10)       : {mean_iou:.4f}\n")
        f.write(f"Mean IoU (present 6)    : {present_miou:.4f}\n\n")
        f.write("Per-Class IoU:\n")
        for i, (name, iou) in enumerate(zip(CLASS_NAMES, avg_class_iou)):
            absent = "  [absent]" if i in ABSENT_TEST_CLASSES else ""
            f.write(f"  {name:<20}: {iou:.4f}{absent}\n" if not np.isnan(iou)
                    else f"  {name:<20}: N/A{absent}\n")
    print(f"\nResults → {results_path}")


if __name__ == "__main__":
    main()
