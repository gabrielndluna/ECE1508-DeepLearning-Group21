"""Detect signatures and stamps in PDFs using trained YOLO model."""

from pathlib import Path
from ultralytics import YOLO
from pdf2image import convert_from_path
import cv2
import numpy as np
from tqdm import tqdm
import json
import time
from datetime import datetime

# Configuration
VALIDATION_MODE = False
PDF_DIR = "pdfs_validation"
MODEL_PATH = "4_models/signature_stamp_detector_v2/weights/best.pt"
OUTPUT_DIR = "5_outputs"
CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.45
GROUND_TRUTH_FILE = "validation_ground_truth.json"

def process_pdf(pdf_path, model, output_dir, confidence, iou):
    pdf_name = Path(pdf_path).stem
    detections = []
    
    try:
        pages = convert_from_path(pdf_path, dpi=300)
        detection_count = 0
        
        for page_idx, page_img in enumerate(pages):
            img_array = cv2.cvtColor(np.array(page_img), cv2.COLOR_RGB2BGR)
            
            results = model.predict(img_array, conf=confidence, iou=iou, verbose=False)
            
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    
                    cropped = img_array[y1:y2, x1:x2]
                    detection_count += 1
                    filename = f"{pdf_name}_{detection_count}.jpg"
                    
                    cv2.imwrite(str(output_dir / filename), cropped)
                    
                    detections.append({
                        'filename': filename,
                        'page': page_idx + 1,
                        'class': class_id,
                        'confidence': conf,
                        'bbox': [x1, y1, x2, y2]
                    })
        
        return {
            'pdf_name': pdf_name,
            'pages': len(pages),
            'total_detections': detection_count,
            'detections': detections,
            'status': 'success'
        }
    except Exception as e:
        return {'pdf_name': pdf_name, 'status': 'error', 'error': str(e)}

def run_detection(pdf_dir, model_path, output_dir, confidence, iou):
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading model: {model_path}")
    model = YOLO(model_path)
    
    pdf_files = list(Path(pdf_dir).glob("*.pdf"))
    print(f"Processing {len(pdf_files)} PDFs\n")
    
    all_results = []
    start_time = time.time()
    
    for pdf_file in tqdm(pdf_files, desc="Processing"):
        result = process_pdf(pdf_file, model, output_path, confidence, iou)
        all_results.append(result)
    
    processing_time = time.time() - start_time
    successful = sum(1 for r in all_results if r['status'] == 'success')
    total_detections = sum(r.get('total_detections', 0) for r in all_results if r['status'] == 'success')
    
    print(f"\nProcessed: {successful}/{len(pdf_files)} PDFs")
    print(f"Total detections: {total_detections}")
    print(f"Time: {processing_time:.2f}s ({processing_time/len(pdf_files):.2f}s per PDF)")
    
    results_file = output_path / f"results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(results_file, 'w') as f:
        json.dump({
            'timestamp': datetime.now().isoformat(),
            'model': str(model_path),
            'statistics': {
                'total_pdfs': len(pdf_files),
                'successful': successful,
                'total_detections': total_detections,
                'processing_time': processing_time
            },
            'per_pdf': all_results
        }, f, indent=2)
    
    print(f"Results: {results_file}")
    return all_results

def validate(pdf_dir, model_path, ground_truth_file, output_dir, confidence):
    results = run_detection(pdf_dir, model_path, output_dir, confidence, IOU_THRESHOLD)
    
    if not Path(ground_truth_file).exists():
        print(f"\nWarning: Ground truth file not found: {ground_truth_file}")
        return
    
    with open(ground_truth_file, 'r') as f:
        ground_truth = json.load(f)
    
    print("\n=== Validation ===")
    total_expected = total_detected = correct = 0
    
    for result in results:
        if result['status'] == 'success':
            name = result['pdf_name']
            detected = result['total_detections']
            
            if name in ground_truth:
                expected = ground_truth[name]
                total_expected += expected
                total_detected += detected
                if detected == expected:
                    correct += 1
                print(f"{name}: Expected {expected}, Detected {detected}")
    
    if total_expected > 0:
        print(f"\nExact match: {correct}/{len(ground_truth)} ({correct/len(ground_truth)*100:.1f}%)")
        print(f"Recall: {total_detected}/{total_expected} ({total_detected/total_expected*100:.1f}%)")

if __name__ == "__main__":
    if VALIDATION_MODE:
        validate(PDF_DIR, MODEL_PATH, GROUND_TRUTH_FILE, OUTPUT_DIR, CONFIDENCE_THRESHOLD)
    else:
        run_detection(PDF_DIR, MODEL_PATH, OUTPUT_DIR, CONFIDENCE_THRESHOLD, IOU_THRESHOLD)
