import os
import json
import tempfile
from pdf_reader import BatchReader

def test_to_jsonl_creates_valid_file():
    test_file = "tests/test_files/empty.pdf"
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jsonl") as tmp:
        output_path = tmp.name
    try:
        batch = BatchReader([test_file])
        batch.to_jsonl(output_path)
        assert os.path.exists(output_path)
        with open(output_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
            assert len(lines) == 1
            data = json.loads(lines[0])
            assert "filename" in data
            assert "text" in data or "error" in data
    finally:
        os.remove(output_path)
