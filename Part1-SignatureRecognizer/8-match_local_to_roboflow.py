"""Match Roboflow annotations to local high-quality images."""

import shutil
from pathlib import Path
from tqdm import tqdm
import yaml

# Configuration
LOCAL_IMAGES = "0_annotation_images"
ROBOFLOW_LABELS = "6_roboflow_data/train/labels"
OUTPUT_DIR = "8_yolo_highquality"

def match_and_organize():
    output_path = Path(OUTPUT_DIR)
    for split in ['train', 'val']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    label_files = list(Path(ROBOFLOW_LABELS).glob("*.txt"))
    print(f"Matching {len(label_files)} Roboflow labels to local images")
    
    matched = 0
    for label_file in tqdm(label_files):
        label_stem = label_file.stem
        original_name = label_stem.split('.rf.')[0] if '.rf.' in label_stem else label_stem
        
        if original_name.endswith('_jpg'):
            original_name = original_name[:-4]
        
        local_img = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = Path(LOCAL_IMAGES) / f"{original_name}{ext}"
            if candidate.exists():
                local_img = candidate
                break
        
        if local_img:
            dst_img = output_path / 'images' / 'train' / f"img_{matched:05d}.jpg"
            dst_label = output_path / 'labels' / 'train' / f"img_{matched:05d}.txt"
            shutil.copy2(local_img, dst_img)
            shutil.copy2(label_file, dst_label)
            matched += 1
    
    config = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/train',
        'names': {0: 'signature-stamp'},
        'nc': 1
    }
    
    with open(output_path / 'data.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\nMatched {matched} images → {output_path.absolute()}")
    print("High-quality dataset ready for training")

if __name__ == "__main__":
    match_and_organize()

