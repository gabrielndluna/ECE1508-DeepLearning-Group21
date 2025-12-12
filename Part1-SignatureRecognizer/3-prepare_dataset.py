"""Organize images and annotations into YOLO dataset structure."""

import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
import yaml
from tqdm import tqdm

OUTPUT_DIR = "3_yolo_dataset"
TRAIN_RATIO = 0.85

def collect_pairs(image_dir, annotation_dir):
    pairs = []
    for img_file in Path(image_dir).rglob('*'):
        if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
            relative = img_file.relative_to(image_dir)
            ann_file = Path(annotation_dir) / relative.parent / f"{img_file.stem}.txt"
            if ann_file.exists():
                pairs.append((img_file, ann_file))
    return pairs

def create_dataset():
    output_path = Path(OUTPUT_DIR)
    for split in ['train', 'val']:
        (output_path / 'images' / split).mkdir(parents=True, exist_ok=True)
        (output_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    print("Collecting image-annotation pairs")
    sig_pairs = collect_pairs("1_signatures", "2_annotations/signatures")
    stamp_pairs = collect_pairs("1_stamps_jpg", "2_annotations/stamps")
    all_pairs = sig_pairs + stamp_pairs
    
    print(f"Total pairs: {len(all_pairs)} ({len(sig_pairs)} signatures, {len(stamp_pairs)} stamps)")
    
    train_pairs, val_pairs = train_test_split(all_pairs, train_size=TRAIN_RATIO, random_state=42, shuffle=True)
    
    print(f"Train: {len(train_pairs)}, Val: {len(val_pairs)}")
    
    def copy_split(pairs, split):
        for i, (img, ann) in enumerate(tqdm(pairs, desc=f"Copying {split}")):
            dst_img = output_path / 'images' / split / f"{split}_{i:05d}{img.suffix}"
            dst_ann = output_path / 'labels' / split / f"{split}_{i:05d}.txt"
            shutil.copy2(img, dst_img)
            shutil.copy2(ann, dst_ann)
    
    copy_split(train_pairs, 'train')
    copy_split(val_pairs, 'val')
    
    config = {
        'path': str(output_path.absolute()),
        'train': 'images/train',
        'val': 'images/val',
        'names': {0: 'signature', 1: 'stamp'},
        'nc': 2
    }
    
    with open(output_path / 'dataset.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"\nDataset ready: {output_path.absolute()}")

if __name__ == "__main__":
    create_dataset()
