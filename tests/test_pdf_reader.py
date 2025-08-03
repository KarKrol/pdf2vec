import pytest
from unittest.mock import mock_open, patch
import json
from pdf_reader import PDFReader, BatchReader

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

def test_batch_1_output():
    text_pdf = "tests/test_files/text.pdf"
    batch_reader = BatchReader([text_pdf])
    result = batch_reader.to_dict()
    assert len(result) == 1
    assert result[0] == PDFReader(text_pdf).to_dict()

def test_batch_2_output():
    pdf_list = [
        "tests/test_files/text.pdf",
        "tests/test_files/empty.pdf",
    ]
    batch_reader = BatchReader(pdf_list)
    result = batch_reader.to_dict()
    assert len(result) == 2

def test_to_jsonl_mocked():
    fake_output = []
    test_data = [{
        "filename": "text.pdf",
        "filepath": "tests/test_files/text.pdf",
        "text": "abc"
    }]
    m = mock_open()
    with patch("builtins.open", m):
        with patch("pdf_reader.BatchReader.to_dict", return_value=test_data):
            batch = BatchReader(["ests/test_files/text.pdf"])
            batch.to_jsonl("fake.jsonl")

    m.assert_called_once_with("fake.jsonl", "w", encoding="utf-8")
    handle = m()
    written_lines = [
        call.args[0].strip()
        for call in handle.write.call_args_list
    ]
    assert len(written_lines)/2 == 1
    assert json.loads(written_lines[0]) == test_data[0]
