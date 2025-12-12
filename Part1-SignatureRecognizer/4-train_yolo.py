"""Train YOLOv8 model for signature and stamp detection."""

from pathlib import Path
from ultralytics import YOLO
import torch
from datetime import datetime

# Configuration
DATA_YAML = "6_roboflow_data/data.yaml"
MODEL_SIZE = "yolov8m.pt"
EPOCHS = 100
BATCH_SIZE = 16
IMG_SIZE = 640
PATIENCE = 20
PROJECT = "4_models"
NAME = "signature_stamp_detector_v2"
DEVICE = None  # None = auto-detect

def train_model(data_yaml, model_size, epochs, batch_size, img_size, patience, project, name, device=None):
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Dataset not found: {data_yaml}")
    
    device = 0 if torch.cuda.is_available() else 'cpu' if device is None else device
    
    print(f"Training: {model_size} on {data_yaml}")
    print(f"Epochs: {epochs}, Batch: {batch_size}, Size: {img_size}, Device: {device}\n")
    
    model = YOLO(model_size)
    
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        patience=patience,
        device=device,
        project=project,
        name=name,
        exist_ok=True,
        optimizer='AdamW',
        cos_lr=True,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1
    )
    
    best_model = Path(project) / name / "weights" / "best.pt"
    print(f"\nModel saved: {best_model}")
    
    metrics = model.val()
    print(f"\nmAP50: {metrics.box.map50:.4f}")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.mp:.4f}")
    print(f"Recall: {metrics.box.mr:.4f}")
    
    if hasattr(metrics.box, 'maps'):
        print("\nPer-class mAP50:")
        class_names = ['signature', 'stamp']
        for class_name, map_val in zip(class_names, metrics.box.maps):
            print(f"  {class_name}: {map_val:.4f}")
    
    summary_file = Path(project) / name / "training_summary.txt"
    with open(summary_file, 'w') as f:
        f.write(f"Completed: {datetime.now()}\n")
        f.write(f"Model: {model_size}\n")
        f.write(f"Dataset: {data_yaml}\n")
        f.write(f"mAP50: {metrics.box.map50:.4f}\n")
        f.write(f"Precision: {metrics.box.mp:.4f}\n")
        f.write(f"Recall: {metrics.box.mr:.4f}\n")
    
    return best_model, metrics

if __name__ == "__main__":
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}\n")
    else:
        print("CPU mode (slower)\n")
    
    train_model(DATA_YAML, MODEL_SIZE, EPOCHS, BATCH_SIZE, IMG_SIZE, PATIENCE, PROJECT, NAME, DEVICE)
    print("\nTraining complete!")
