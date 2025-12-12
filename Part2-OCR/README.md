This project fine-tunes the GOT-OCR2.0(General OCR Theory) model to extract text from complex, noisy stamps found on Paraguayan legal documents. By utilizing Low-Rank Adaptation(LoRA,) we adapted the 562M parameter Vision-Language Model to a specialized domain with limited compute resources.
 
## Results
The model was trained on a custom dataset of 50 labeled stamp images and validated on 10 held-out samples.
 
| Metric | Base Model (Zero-Shot) | Fine-Tuned (Epoch 10) | Improvement |
| **Global CER** | ~0.35 | **0.1040** | **~70% Reduction** |
| **Legibility** | Unreliable on cursive | ~90% Character Accuracy | High |
 
Run Instruction:
Clone the repo, training file requires a folder called “Samples” in its folder, and inference require a fine_tuned_model folder.