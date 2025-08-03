import pytest
from pdf_reader import PDFReader

def test_filename_extraction():
    reader = PDFReader("tests/test_files/text.pdf")
    assert reader.filename == "text.pdf"

def test_text_extraction_nonempty():
    reader = PDFReader("tests/test_files/text.pdf")
    text = reader.extract_text()
    assert isinstance(text, str)
    assert len(text.strip()) > 0

def test_text_extraction_empty():
    reader = PDFReader("tests/test_files/empty.pdf")
    text = reader.extract_text()
    assert text.strip() == ""

def test_text_extraction_img():
    reader = PDFReader("tests/test_files/img.pdf")
    text = reader.extract_text()
    assert isinstance(text, str)
    assert len(text.strip()) > 0

def test_dict_output():
    reader = PDFReader("tests/test_files/text.pdf")
    result = reader.to_dict()
    assert "filename" in result
    assert "text" in result