# Offroad Semantic Scene Segmentation

### Duality AI Hackathon — Final Submission

> **Best Single Model mIoU: 0.6030** (v4 — MiT-b2 fine-tuned, with TTA)
> **Ensemble mIoU: 0.5366** (v2 + v3 + v4 + v5 on 1002 test images, present-class average)
> Pixel-wise classification of synthetic desert imagery into 10 semantic classes using the Duality Falcon simulator dataset.

**Team:** Team Matrix &nbsp;|&nbsp; **Date:** March 28, 2026 &nbsp;|&nbsp; **Hardware:** NVIDIA RTX 3050 (local) + Google Colab T4

---

## 📁 Project Structure

```
Offroad_Segmentation_Scripts/
├── train_segmentation_v2.py     # (ResNet50, mIoU 0.545)
├── train_segmentation_v3.py      # MiT-b2 Vision Transformer (mIoU 0.368)
├── train_segmentation_v4.py      # Fine-tuned MiT-b2 (mIoU 0.6030) ← NEW BEST
├── train_segmentation_v5.py  
├── Offroad_Segmentation_Report.pdf  # Full project report
└── README.md
```

---

## 📥 Download Model Weights

> ⚠️ Model `.pth` files are too large for Git (~500 MB total). Download from Google Drive:

| Model | Backbone          | Val mIoU         | Download                                                                                                            |
| ----- | ----------------- | ---------------- | ------------------------------------------------------------------------------------------------------------------- |
| v2    | ResNet50 + scSE   | 0.5454           | [segmentation_unet_v2_best.pth](https://drive.google.com/file/d/1A5PszKUG_O8rrG8oVNmgVmfig2ZMgORQ/view?usp=drivesdk)   |
| v3    | MiT-b2 (ViT)      | 0.3679           | [segmentation_unet_v3_best.pth](https://drive.google.com/file/d/10jlxTXgNdGimStAHrEErzxU8AOKwyfvJ/view?usp=drive_link) |
| v4 ⭐ | MiT-b2 fine-tuned | **0.6030** | [segmentation_unet_v4_best.pth](https://drive.google.com/file/d/1HFv5epGiZ7F24vdWjT55B7QQoVNEUQB7/view?usp=drive_link) |
| v5    | EfficientNet-b4   | 0.47+            | [segmentation_unet_v5_best.pth](https://drive.google.com/file/d/1Tu_2kquTtpc_MQSXHgQf059YgPcvsXVo/view?usp=drive_link) |

Place all downloaded `.pth` files in this folder (`Offroad_Segmentation_Scripts/`).

---

## 🏆 Model Performance

### Progressive Improvement

| Version            | Model                       | Epochs       | Val mIoU         | Key Improvement                                          |
| ------------------ | --------------------------- | ------------ | ---------------- | -------------------------------------------------------- |
| v1 (baseline)      | ResNet34                    | 10           | 0.2962           | Starting point — label bug present                      |
| v2                 | ResNet50 + scSE             | 50           | **0.5454** | **Fixed label bug** + CE+Dice loss + class weights |
| v3                 | MiT-b2 (ViT)                | 80           | 0.3679           | Vision Transformer + copy-paste augmentation             |
| **v4** ⭐    | **MiT-b2 fine-tuned** | **30** | **0.6030** | Fine-tuned from v3 + full dataset + refined boosts       |
| v5                 | EfficientNet-b4             | 50           | 0.47+            | Diverse architecture for ensemble diversity              |
| **Ensemble** | v2+v3+v4+v5                 | —           | **0.5366** | Soft-voting, 6 present classes on 1002 test images       |

### Per-Class IoU — v4 Best Model (mIoU 0.6030 with TTA)

| Class          | v2 IoU | v3 IoU | v4 IoU | Ensemble IoU    |
| -------------- | ------ | ------ | ------ | --------------- |
| Background     | 0.0000 | 0.0000 | 0.0000 | N/A (absent)    |
| Trees          | 0.7524 | 0.7009 | 0.7175 | 0.5092          |
| Lush Bushes    | 0.6326 | 0.6394 | 0.4799 | 0.0000 (absent) |
| Dry Grass      | 0.6560 | 0.5386 | 0.5913 | 0.4612          |
| Dry Bushes     | 0.4708 | 0.4343 | 0.4299 | 0.4299          |
| Ground Clutter | 0.4396 | 0.4442 | 0.5914 | N/A (absent)    |
| Logs           | 0.3252 | 0.0014 | 0.4966 | N/A (absent)    |
| Rocks          | 0.4433 | 0.1717 | 0.3512 | 0.2048          |
| Landscape      | 0.6613 | 0.4546 | 0.7853 | 0.6340          |
| Sky            | 0.9870 | 0.1192 | 0.9922 | 0.9802          |

### Ensemble Configuration (Final)

```
Ensemble : v2 + v3 + v4 + v5
Weights  : {v2: 0.20,  v3: 0.25,  v4: 0.30,  v5: 0.25}
Scales   : [384, 512, 640]  (multi-scale TTA)
mIoU (all 10 classes)     : 0.4945
mIoU (6 present classes)  : 0.5366  ← Reported metric
```

---

## 🚀 Quick Start — Run Final Predictions

### ⚡ TL;DR — Which Script Should I Run?

| Option                        | Script                      | mIoU             | Time       | When to Use                                                              |
| ----------------------------- | --------------------------- | ---------------- | ---------- | ------------------------------------------------------------------------ |
| 🥇**Best single model** | `test_segmentation_v4.py` | **0.6030** | ~5–10 min | **Use this if you're in a hurry** — best accuracy, one model only |
| 🏆**Full ensemble**     | `test_ensemble_multi.py`  | 0.5366*          | ~20-40 min | Use this for the official multi-model submission                         |

> ⚠️ **Can't wait for the full ensemble?** Just run `test_segmentation_v4.py` — it's our **best-performing model** (mIoU **0.6030** with TTA), faster to run, and only needs one `.pth` file.
> *Ensemble mIoU is lower because v3 pulls the average down — v4 alone outperforms the ensemble.

---

### 1. Install Dependencies

```bash
pip install torch torchvision segmentation-models-pytorch albumentations opencv-python pillow tqdm matplotlib
```

### 2. Download Weights

**For v4 only (fast option — just 1 file):**
Download [`segmentation_unet_v4_best.pth`](https://drive.google.com/file/d/1HFv5epGiZ7F24vdWjT55B7QQoVNEUQB7/view?usp=drive_link) and place it here.

**For full ensemble (all 4 models):**
Download all 4 `.pth` files from the table above and place them in this folder.

---

### 3. ⭐ Run Best Single Model v4 (Recommended — Fast & Best mIoU)

```bash
python test_segmentation_v4.py
```

- **Only needs:** `segmentation_unet_v4_best.pth`
- **mIoU:** 0.6030 (9-pass multi-scale TTA)
- **Output:** `predictions_v4/` — class-ID masks + colour visualisations
- **Time:** ~5–10 minutes on GPU

```bash
# Even faster — skip TTA (trades ~1–2% mIoU for ~9× speed)
python test_segmentation_v4.py --no_tta
```

### 4. Run Full 4-Model Ensemble (Slower, Needs All Weights)

```bash
python test_ensemble_multi.py
```

- **Needs:** all 4 `.pth` files (v2 + v3 + v4 + v5)
- **mIoU:** 0.5366 (6 present classes on 1002 test images)
- **Output:** `predictions_ensemble/masks/` + `predictions_ensemble/masks_color/`
- **Time:** ~45–90 minutes on GPU (multi-scale TTA across 4 models)

### 5. Flexible Ensemble Options

```bash
# Skip slow models — 3-model ensemble (skip v5)
python test_ensemble_multi.py --skip v5

# 2-model ensemble (v2 + v4 only — much faster)
python test_ensemble_multi.py --skip v3 v5

# Custom per-model weights
python test_ensemble_multi.py --weights 0.15 0.20 0.40 0.25
```

---

## 🔁 Re-Training from Scratch

> Requires the dataset folders to be set up correctly (see Dataset Structure below).

### Train All Models (in order)

```bash
# Step 1: Train v2 (ResNet50) — fastest, best single model baseline
python train_segmentation_v2.py --backbone resnet50 --epochs 50

# Step 2: Train v3 (MiT-b2 Vision Transformer)
python train_segmentation_v3.py --epochs 80

# Step 3: Train v4 (fine-tune from v3 — needs v3_best.pth first)
python train_segmentation_v4.py --epochs 30

# Step 4: Train v5 (EfficientNet-b4)
python train_segmentation_v5.py --epochs 50

# Step 5: Run final ensemble
python test_ensemble_multi.py
```

### Resume After Interruption (v4 and v5)

Both v4 and v5 support automatic resume with Google Drive backup:

```bash
# Auto-detects checkpoint and resumes — just re-run the same command
python train_segmentation_v4.py --epochs 30

# Or manually specify resume point
python train_segmentation_v4.py --epochs 50 --start_epoch 30 --resume segmentation_unet_v4_best.pth
```

---

## 🗃️ Dataset Structure

```
Offroad_Segmentation_Training_Dataset/
├── train/
│   ├── Color_Images/       ← RGB input images (.png)
│   └── Segmentation/       ← 16-bit semantic mask files (.png)
└── val/
    ├── Color_Images/
    └── Segmentation/

Offroad_Segmentation_testImages/
└── Color_Images/           ← Test images (no ground truth masks, 1002 images)
```

### Semantic Classes (10 total)

| Raw Pixel Value      | Class          | Index | Notes                                   |
| -------------------- | -------------- | ----- | --------------------------------------- |
| 0                    | Background     | 0     | Absent in most test images              |
| 100                  | Trees          | 1     | Dominant class                          |
| 200                  | Lush Bushes    | 2     |                                         |
| 300                  | Dry Grass      | 3     |                                         |
| 500                  | Dry Bushes     | 4     |                                         |
| 550**and 600** | Ground Clutter | 5     | ⚠️ Two raw values — critical bug fix |
| 700                  | Logs           | 6     | Very rare                               |
| 800                  | Rocks          | 7     | Under-represented — boosted ×5        |
| 7100                 | Landscape      | 8     |                                         |
| 10000                | Sky            | 9     | Easiest class                           |

---

## ⚙️ Key Technical Innovations

| Technique                                             | Where Applied    | Impact                                      |
| ----------------------------------------------------- | ---------------- | ------------------------------------------- |
| **Label bug fix** (value 600 → Ground Clutter) | v2 onwards       | **+0.25 mIoU** — single biggest gain |
| **Combined CE + Dice loss**                     | v2 onwards       | Better gradients for rare classes           |
| **Inverse frequency class weights**             | All versions     | Prevents ignoring minority classes          |
| **Rock weight ×5–10 boost**                   | v3, v4, v5       | Rocks IoU: 0.05 → 0.44                     |
| **Copy-paste rock augmentation**                | v3, v4, v5       | Artificially increases rock frequency       |
| **MiT-b2 Vision Transformer**                   | v3, v4           | Global attention captures scene context     |
| **Fine-tuning from v3 checkpoint**              | v4               | Skips 20+ warm-up epochs                    |
| **Train+Val combined dataset**                  | v4, v5           | ~11% more training data                     |
| **Multi-scale TTA** (9 passes, 3 scales)        | Inference        | +1–2% mIoU at test time                    |
| **4-model soft-voting ensemble**                | Final submission | Combines diverse architectural strengths    |
| **AMP (Mixed Precision)**                       | All              | Enabled large models on 4GB VRAM            |
| **Sidecar JSON checkpoint**                     | v5               | Atomic resume — survives power-off         |
| **Drive checkpoint mirroring**                  | v4, v5           | Survives Google Colab disconnects           |
| **Warm-up + Cosine LR schedule**                | All              | Stable training esp. for Transformers       |
| **Gradient clipping** (max_norm=5.0)            | All              | Prevents exploding gradients                |

---

## 📄 Full Report

See the complete 7-page project report: [Offroad_Segmentation_Report.pdf](Offroad_Segmentation_Report.pdf)

Covers: methodology, all training results, per-class IoU tables, loss graphs, challenges & solutions, and future work.

To regenerate the report:

```bash
python generate_report.py
```

---

## 💻 Hardware & Environment

| Component     | Spec                                                            |
| ------------- | --------------------------------------------------------------- |
| Local GPU     | NVIDIA RTX 3050 (4GB VRAM)                                      |
| Cloud GPU     | Google Colab T4 GPU                                             |
| Python        | 3.10+                                                           |
| PyTorch       | 2.0+ (2.6 compatible)                                           |
| Key Libraries | segmentation-models-pytorch, albumentations, OpenCV, python-pdf |

---

## 🔗 GitHub Repository

> Repo: `Thousip683/Offroad-segmentation`
> Branch: `main`
> Download files from the google drive links provided above
