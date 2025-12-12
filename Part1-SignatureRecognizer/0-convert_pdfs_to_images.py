"""Convert PDFs to images for manual annotation."""

from pdf2image import convert_from_path
from pathlib import Path
from tqdm import tqdm

# Configuration
PDF_DIR = "pdfs_validation"
OUTPUT_DIR = "0_annotation_images"
MAX_PDFS = None  # None = all PDFs
DPI = 200

def convert_pdfs():
    pdf_path = Path(PDF_DIR)
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create classes file for annotation tools
    (output_path / "classes.txt").write_text("signature\nstamp\n")
    
    pdf_files = list(pdf_path.glob("*.pdf"))[:MAX_PDFS] if MAX_PDFS else list(pdf_path.glob("*.pdf"))
    
    print(f"Converting {len(pdf_files)} PDFs to images at {DPI} DPI")
    total_pages = 0
    
    for pdf_file in tqdm(pdf_files, desc="Converting PDFs"):
        try:
            pages = convert_from_path(pdf_file, dpi=DPI)
            for page_num, page_img in enumerate(pages, start=1):
                image_filename = f"{pdf_file.stem}_page{page_num}.jpg"
                page_img.save(output_path / image_filename, 'JPEG', quality=90)
                total_pages += 1
        except Exception as e:
            print(f"Error converting {pdf_file.name}: {e}")
    
    print(f"\nConverted {total_pages} pages → {output_path.absolute()}")
    print("Next: Annotate in Roboflow, then export labels")

if __name__ == "__main__":
    Path("0_annotation_labels").mkdir(exist_ok=True)
    convert_pdfs()
