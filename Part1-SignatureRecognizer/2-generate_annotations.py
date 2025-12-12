"""Auto-generate YOLO annotations for isolated signature/stamp images."""

from pathlib import Path
import cv2
from tqdm import tqdm

THRESHOLD = 240
PADDING = 5

def find_bbox(image_path):
    """Find bounding box of non-white content."""
    img = cv2.imread(str(image_path))
    if img is None:
        return None
    
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if not contours:
        h, w = img.shape[:2]
        margin = int(min(w, h) * 0.1)
        x, y, bbox_w, bbox_h = margin, margin, w - 2*margin, h - 2*margin
    else:
        x_min = min(cv2.boundingRect(c)[0] for c in contours)
        y_min = min(cv2.boundingRect(c)[1] for c in contours)
        x_max = max(cv2.boundingRect(c)[0] + cv2.boundingRect(c)[2] for c in contours)
        y_max = max(cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] for c in contours)
        
        x = max(0, x_min - PADDING)
        y = max(0, y_min - PADDING)
        bbox_w = min(img.shape[1] - x, x_max - x_min + 2*PADDING)
        bbox_h = min(img.shape[0] - y, y_max - y_min + 2*PADDING)
    
    img_h, img_w = img.shape[:2]
    x_center = ((x + bbox_w / 2) / img_w)
    y_center = ((y + bbox_h / 2) / img_h)
    norm_w = bbox_w / img_w
    norm_h = bbox_h / img_h
    
    return max(0, min(1, x_center)), max(0, min(1, y_center)), max(0, min(1, norm_w)), max(0, min(1, norm_h))

def generate_annotations(image_dir, output_dir, class_id):
    image_path = Path(image_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    images = list(image_path.rglob("*.jpg")) + list(image_path.rglob("*.png"))
    print(f"Generating annotations for {len(images)} images (class {class_id})")
    
    success = 0
    for img_file in tqdm(images):
        bbox = find_bbox(img_file)
        if bbox:
            relative_path = img_file.relative_to(image_path)
            annotation_file = output_path / relative_path.parent / f"{img_file.stem}.txt"
            annotation_file.parent.mkdir(parents=True, exist_ok=True)
            annotation_file.write_text(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n")
            success += 1
    
    return success

if __name__ == "__main__":
    print("Generating YOLO annotations\n")
    
    sig_count = generate_annotations("1_signatures", "2_annotations/signatures", class_id=0)
    stamp_count = generate_annotations("1_stamps_jpg", "2_annotations/stamps", class_id=1)
    
    print(f"\nTotal annotations: {sig_count + stamp_count}")
    print(f"  Signatures: {sig_count}")
    print(f"  Stamps: {stamp_count}")
