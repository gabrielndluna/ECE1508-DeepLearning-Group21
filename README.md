#Signum – Signature and Stamp Recognition System

This repository contains the full implementation of Signum, a two-stage deep learning system designed to detect handwritten signatures and ink-based stamps in legal documents and extract their textual content.

The project is organized into two main components:

##Part1 – SignatureRecognizer

This folder contains the complete pipeline for signature and stamp detection using a YOLO-based object detector.
It includes dataset preparation, training scripts, inference utilities, and annotation guidelines.
A detailed description of how to run the detection model is provided in the README inside this folder.

##Part2 – OCR

This folder contains the code for stamp text extraction using a LoRA-fine-tuned GOT-OCR2 model.
It includes training scripts, preprocessing steps, and inference examples.
Usage instructions and environment setup details are located in the README inside this folder.

Each component is fully documented independently so users can run them separately or as part of the full Signum pipeline.

For questions or contributions, feel free to open an issue or submit a pull request.