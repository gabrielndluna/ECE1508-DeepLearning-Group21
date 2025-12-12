"""Convert BMP stamps to JPG format."""

from pathlib import Path
from PIL import Image
from tqdm import tqdm

INPUT_DIR = "1_stamps_bmp"
OUTPUT_DIR = "1_stamps_jpg"

def convert_stamps():
    input_path = Path(INPUT_DIR)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    
    bmp_files = list(input_path.glob("*.bmp"))
    print(f"Converting {len(bmp_files)} BMP files to JPG")
    
    for bmp_file in tqdm(bmp_files):
        try:
            img = Image.open(bmp_file)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            img.save(output_path / f"{bmp_file.stem}.jpg", 'JPEG', quality=95)
        except Exception as e:
            print(f"Error: {bmp_file.name}: {e}")
    
    print(f"Saved to: {output_path.absolute()}")

if __name__ == "__main__":
    convert_stamps()
