# Person Detection Evaluation Report (Phase B & C)

**Model:** `YOLOv8n` (`yolov8n.pt`, `class=0` person only)  
**Size:** `6.25` MB  
**Device:** `cuda` | **Confidence:** `0.35` | **IoU:** `0.45`  
**CUDA Allocated (SmokeNet-Lite + YOLOv8n):** `28.74 MB`

## 1. Latency & Sanity Checks (Measured)
- **YOLOv8n Load Time:** `514.05 ms`
- **Blank Frame False Positives:** `0` detections (`795.17 ms`)
- **Average Person Detection Inference:** `29.23 ms` (~`34.21 FPS`)

## 2. Original vs SmokeNet-Lite Enhanced Comparison (Unannotated Restoration Subsets)
- **Fo-Haze Sample (20 pairs):**
  - Detections on Original Hazy: `0`
  - Detections on SmokeNet-Lite Enhanced: `0`
  - Detections on Clear Reference: `0`
- **Unpaired Real Smoke Sample (20 images):**
  - Detections on Original Smoke: `0`
  - Detections on SmokeNet-Lite Enhanced: `0`

## 3. Ground-Truth Annotation Limitation (Honest Reporting)
- **Precision / Recall / F1 / mAP@50 / mAP@50:95:** **Incomplete — Not Available on existing datasets.**
- Existing project datasets (`RESIDE ITS`, `HCGAN`, `Fo-Haze`, `SMOKE_unpaired_training`) contain **0** person bounding-box annotations.
- In accordance with strict evaluation rules, unannotated images are **not** treated as ground truth and accuracy percentages are **not** fabricated.
