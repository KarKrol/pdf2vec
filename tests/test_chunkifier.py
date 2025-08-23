import pytest
from unittest.mock import mock_open, patch
import json
import tempfile

from chromdb_handler import Chunkifier


def test_chunkifier_short_text():
    chunkifier = Chunkifier(chunk_size=100)
    chunkifier.data = [{"filename": "short.pdf", "text": "test text"}]
    chunks = chunkifier.chunkify()
    assert len(chunks) == 1
    assert chunks[0]["metadata"]["filename"] == "short.pdf"
    assert chunks[0]["metadata"]["chunk_index"] == 0
    assert chunks[0]["text"] == "test text"

def test_chunkifier_long_text():
    text = "test text " * 500
    chunkifier = Chunkifier(chunk_size=100)
    chunkifier.data = [{"filename": "long.pdf", "text": text}]
    chunks = chunkifier.chunkify()
    assert len(chunks) == 10
    assert all("text" in c and "metadata" in c for c in chunks)
    assert chunks[0]["metadata"]["chunk_index"] == 0
    assert chunks[1]["metadata"]["chunk_index"] == 1

def test_chunkifier_empty_data():
    chunkifier = Chunkifier()
    chunkifier.data = []
    chunks = chunkifier.chunkify()
    assert chunks == []

def test_chunkifier_load_from_jsonl():
    lines = [
        json.dumps({"filename": "a.pdf", "text": "a b c d"}),
        json.dumps({"filename": "b.pdf", "text": "e f g h"})
    ]
    with tempfile.NamedTemporaryFile(mode="w+", suffix=".jsonl", delete=False) as f:
        f.write("\n".join(lines))
        f.flush()
        path = f.name
    chunkifier = Chunkifier(chunk_size=2)
    chunkifier.load_from_jsonl(path)
    chunks = chunkifier.chunkify()
    assert len(chunks) == 4
    assert chunks[0]["metadata"]["filename"] == "a.pdf"
    assert chunks[-1]["metadata"]["filename"] == "b.pdf"

def test_chunkifier_odd_chunk():
    text = "text " * 501
    chunkifier = Chunkifier(chunk_size=500)
    chunkifier.data = [{"filename": "long.pdf", "text": text}]
    chunks = chunkifier.chunkify()
    assert len(chunks) == 2
    assert chunks[1]["metadata"]["chunk_index"] == 1
    assert len(chunks[1]["text"].split()) == 1
