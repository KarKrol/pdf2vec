import fitz
from PIL import Image
import pytesseract
from typing import List
from pathlib import Path
from functools import cached_property
from concurrent.futures import ProcessPoolExecutor
import json
import logging
from tqdm import tqdm

logger = logging.getLogger(__name__)

class PDFReader:
    def __init__(self, filepath: str, min_char: int=20):
        self.filename = Path(filepath).name
        self.filepath = filepath
        self.min_char = min_char

    @cached_property
    def _extract(self) -> str:
        text = ""
        try:
            with fitz.open(self.filepath) as pdf:
                pbar = tqdm(pdf)
                pbar.set_description(f"Reading {self.filename}")
                for page in tqdm(pdf):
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
        except fitz.FileDataError as e:
            logging.error(f"Damaged pdf: {self.filename} ({e})")
        except PermissionError as e:
            logging.error(f"Not permitted to open pdf: {self.filename} ({e})")
        except FileNotFoundError as e:
            logging.error(f"Missing pdf: {self.filename} ({e})")
        except Exception as e:
            logging.error(f"Error reading pdf: {self.filename} ({e})")
        return text

    def __str__(self) -> str:
        return f"{self.filename} ({self.filepath})"

    def extract_text(self) -> str:
        return self._extract

    def to_dict(self) -> dict:
        return {
            "filename": self.filename,
            "filepath": self.filepath,
            "text": self._extract,
        }


class BatchReader:
    def __init__(
        self,
        file_list: List[str],
        min_char: int=20,
        max_workers: int=4
    ):
        self.files = file_list
        self.min_char = min_char
        self.max_workers = max_workers

    def __str__(self) -> str:
        file_list = "\n- ".join(self.files)
        return f"{len(self.files)} files: {file_list}"

    def _get_dict(self, pdf_path: str) -> dict:
        pdf = PDFReader(pdf_path, min_char=self.min_char)
        return pdf.to_dict()

    def to_dict(self) -> List[dict]:
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            return list(executor.map(self._get_dict, self.files))

    def to_jsonl(self, output: str):
        with open(output, "w", encoding="utf-8") as jl:
            for j in self.to_dict():
                print(json.dumps(j, ensure_ascii=False), file=jl)
