import fitz
from PIL import Image
import pytesseract
from pathlib import Path
from functools import cached_property

class PDFReader:
    def __init__(self, filepath: str, min_char: int=20):
        self.filename = Path(filepath).name
        self.filepath = filepath
        self.min_char = min_char

    @cached_property
    def _extract(self) -> str:
        text = ""
        with fitz.open(self.filepath) as pdf:
            for page in pdf:
                page_text = page.get_text()
                if len(page_text.strip()) < self.min_char:
                    pix = page.get_pixmap(dpi=300)
                    img = Image.frombytes(
                        "RGB",
                        [pix.width, pix.height],
                        pix.samples
                    )
                    page_text = pytesseract.image_to_string(img)
                text += page_text
        return text

    def __str__(self) -> str:
        return f"{self.filename} ({self.filepath})"

    def extract_text(self) -> str:
        return self._extract()

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "text": self._extract
        }
