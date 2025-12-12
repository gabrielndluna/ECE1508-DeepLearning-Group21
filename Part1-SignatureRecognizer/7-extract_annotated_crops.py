"""Extract individual crops from annotated images."""

import cv2
from pathlib import Path
from tqdm import tqdm

# Configuration
IMAGES_DIR = "0_annotation_images"
LABELS_DIR = "6_roboflow_data/train/labels"
OUTPUT_DIR = "7_crops"
MIN_SIZE = 20
PADDING = 10

def extract_crops():
    images_path = Path(IMAGES_DIR)
    labels_path = Path(LABELS_DIR)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    
    image_files = list(images_path.glob("*.jpg")) + list(images_path.glob("*.png"))
    print(f"Extracting crops from {len(image_files)} images")
    
    total_crops = 0
    
    for img_file in tqdm(image_files):
        # Match Roboflow label files (handles .rf. suffix)
        label_file = None
        for pattern in [f"{img_file.stem}.txt", f"{img_file.stem}_jpg.rf.*.txt", f"{img_file.stem}.rf.*.txt"]:
            matches = list(labels_path.glob(pattern))
            if matches:
                label_file = matches[0]
                break
        
        if not label_file:
            continue
        
        img = cv2.imread(str(img_file))
        if img is None:
            continue
        
        img_h, img_w = img.shape[:2]
        
        with open(label_file, 'r') as f:
            for idx, line in enumerate(f, start=1):
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                
                class_id, x_c, y_c, w, h = map(float, parts[:5])
                
                x1 = max(0, int((x_c - w/2) * img_w) - PADDING)
                y1 = max(0, int((y_c - h/2) * img_h) - PADDING)
                x2 = min(img_w, int((x_c + w/2) * img_w) + PADDING)
                y2 = min(img_h, int((y_c + h/2) * img_h) + PADDING)
                
                if (x2 - x1) >= MIN_SIZE and (y2 - y1) >= MIN_SIZE:
                    crop = img[y1:y2, x1:x2]
                    crop_file = output_path / f"{img_file.stem}_crop{idx}.jpg"
                    cv2.imwrite(str(crop_file), crop)
                    total_crops += 1
    
    print(f"\nExtracted {total_crops} crops → {output_path.absolute()}")

if __name__ == "__main__":
    extract_crops()
