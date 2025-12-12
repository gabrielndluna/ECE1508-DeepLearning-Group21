# Signature & Stamp Detection System

YOLOv8-based automated detection and extraction of signatures and stamps from PDF documents.

## Quick Start

```bash
pip install -r requirements.txt
python 4-train_yolo.py
python 5-detect_signatures.py
```

---

## Project Structure

### Scripts (Run in Order)

**0-convert_pdfs_to_images.py** - Convert PDFs to images for manual annotation
- Input: `pdfs_validation/` or `pdfs_train/`
- Output: `0_annotation_images/`
- Use: Prepare images for annotation in Roboflow

**1-prepare_stamps.py** - Convert BMP stamps to JPG
- Input: `1_stamps_bmp/`
- Output: `1_stamps_jpg/`
- Use: One-time data preparation

**2-generate_annotations.py** - Auto-generate YOLO labels for isolated images
- Input: `1_signatures/`, `1_stamps_jpg/`
- Output: `2_annotations/`
- Use: Creates bounding boxes for white-background images

**3-prepare_dataset.py** - Organize into YOLO format
- Input: `1_signatures/`, `1_stamps_jpg/`, `2_annotations/`
- Output: `3_yolo_dataset/`
- Use: Prepares dataset with train/val split

**4-train_yolo.py** - Train YOLOv8 model
- Input: Dataset YAML (`3_yolo_dataset/` or `6_roboflow_data/`)
- Output: `4_models/[run_name]/weights/best.pt`
- Use: Train detection model

**5-detect_signatures.py** - Run inference on PDFs
- Input: PDFs + trained model
- Output: `5_outputs/` (individual signature/stamp JPGs)
- Use: Extract signatures/stamps from documents

**7-extract_annotated_crops.py** - Extract crops from annotations
- Input: `0_annotation_images/`, `6_roboflow_data/`
- Output: `7_crops/`
- Use: Visualize/verify annotations

**8-match_local_to_roboflow.py** - Combine local images with Roboflow labels
- Input: `0_annotation_images/`, `6_roboflow_data/`
- Output: `8_yolo_highquality/`
- Use: High-quality training data

### Data Folders

**Input Data (Raw) - Must Be Downloaded:**
- `pdfs_train/` - Training PDF documents. Download from: https://drive.google.com/drive/folders/1dQ9Z6LN5Tscs304XdMypapYuNnUstUJ1?usp=sharing
- `pdfs_validation/` - Validation PDFs with ground truth. Download from: https://drive.google.com/drive/folders/1dQ9Z6LN5Tscs304XdMypapYuNnUstUJ1?usp=sharing
- `1_signatures/` - **EMPTY - Download required.** Isolated signature images (6,010 JPG). Download from: https://data.mendeley.com/datasets/c5mfhr2xcz/1
- `1_stamps_bmp/` - **EMPTY - Download required.** Stamp images in BMP format (1,557 files). Download from: https://data.mendeley.com/datasets/ktr99fc826/3

**Generated Data (Can Be Recreated by Running Scripts):**
- `0_annotation_images/` - PDF pages converted to images. *Regenerate with `0-convert_pdfs_to_images.py`*
- `1_stamps_jpg/` - Stamps converted to JPG. *Regenerate with `1-prepare_stamps.py`*
- `2_annotations/` - Auto-generated YOLO labels. *Regenerate with `2-generate_annotations.py`*
- `3_yolo_dataset/` - Organized YOLO dataset (isolated images). *Regenerate with `3-prepare_dataset.py`*
- `8_yolo_highquality/` - High-quality matched dataset. *Regenerate with `8-match_local_to_roboflow.py`*

**Outputs:**
- `4_models/` - Trained models and metrics. Contains trained weights (`best.pt`). *Can be retrained with `4-train_yolo.py`*
- `5_outputs/` - Detected signatures/stamps from PDFs. *Previous outputs were deleted due to size. Regenerate by re-running inference with `5-detect_signatures.py`*
- `7_crops/` - Individual annotated crops. *Regenerate with `7-extract_annotated_crops.py`*

---

## Workflows

### Workflow 1: Train on Isolated Images (Baseline)

```bash
python 1-prepare_stamps.py          # Convert BMPs
python 2-generate_annotations.py    # Generate labels
python 3-prepare_dataset.py         # Organize dataset
python 4-train_yolo.py              # Train model
python 5-detect_signatures.py       # Test inference
```

**Result:** Model works on isolated images but fails on real documents.

### Workflow 2: Train with Manual Annotations (Production)

```bash
# 1. Prepare images for annotation
python 0-convert_pdfs_to_images.py

# 2. Annotate in Roboflow
#    - Upload images from 0_annotation_images/
#    - Draw bounding boxes
#    - Export as YOLOv8 → 6_roboflow_data/

# 3. Train on annotated data
python 4-train_yolo.py              # Uses 6_roboflow_data/

# 4. Run inference
python 5-detect_signatures.py
```

**Result:** Model detects signatures/stamps in real documents.

### Workflow 3: High-Quality Training

```bash
# If Roboflow compressed images, match labels to local files
python 8-match_local_to_roboflow.py
# Then update DATA_YAML in 4-train_yolo.py to use 8_yolo_highquality/
python 4-train_yolo.py
```

---

## Configuration

All scripts have configuration sections at the top. Edit before running:

**4-train_yolo.py:**
```python
DATA_YAML = "6_roboflow_data/data.yaml"  # Dataset path
MODEL_SIZE = "yolov8m.pt"                # Model size
EPOCHS = 100                              # Training epochs
BATCH_SIZE = 16                           # Batch size
```

**5-detect_signatures.py:**
```python
VALIDATION_MODE = False                  # Enable validation
PDF_DIR = "pdfs_validation"              # PDF folder
MODEL_PATH = "4_models/.../best.pt"      # Model path
CONFIDENCE_THRESHOLD = 0.25              # Detection threshold
```

---

## Key Findings

### Run 1: Isolated Images (Baseline)
- Dataset: 7,567 isolated signatures/stamps
- Training mAP50: 0.994 (excellent on clean images)
- Inference: Failed - detected text/full pages
- **Issue:** Training-inference distribution mismatch

### Run 2: Manual Annotations (50 pages)
- Dataset: 50 annotated PDF pages
- Approach: Combined signature+stamp class
- Result: Detects individual objects (not pages)
- **Learning:** Document context is essential

### Run 3: Scaled Annotations (165 pages)
- Dataset: 165 annotated PDF pages
- Quality: Matched to local high-res images
- Result: Best performance
- **Success:** Proper detection on real documents

---

## Requirements

```bash
pip install -r requirements.txt
```

**System dependencies:**
- Poppler (for PDF conversion)
  - Windows: https://github.com/oschwartz10612/poppler-windows/releases/
  - Linux: `sudo apt-get install poppler-utils`

**Annotation tool:**
- Roboflow (web-based, free tier)

---

## Validation

Create `validation_ground_truth.json`:
```json
{
  "document_name": 5,
  "another_doc": 3
}
```

Run validation:
```python
# In 5-detect_signatures.py:
VALIDATION_MODE = True
```

---

## Results Location

**Training:**
- Models: `4_models/[run_name]/weights/best.pt`
- Metrics: `4_models/[run_name]/results.png`
- Summary: `4_models/[run_name]/training_summary.txt`

**Inference:**
- Images: `5_outputs/*.jpg`
- Metadata: `5_outputs/results_*.json`

---

## Notes

- Scripts 1-3: For baseline training (isolated images)
- Script 0: For preparing manual annotation
- Scripts 4-5: Core training and inference
- Scripts 7-8: Helper utilities

Training time: 2-4 hours (CPU), 30-60 min (GPU)
