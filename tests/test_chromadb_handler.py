import pytest
import uuid
from unittest.mock import MagicMock, patch
from chromdb_handler import ChromaDBHandler, PDFSearchClient

@pytest.fixture
def test_chunks():
    return [
        {
            "text": "Hello world",
            "metadata": {
                "filename": "doc1",
                "chunk_index": 0
            },
            "embedding": [0.1, 0.2, 0.3]
        },
        {
            "text": "Foo bar",
            "metadata": {
                "filename": "doc2",
                "chunk_index": 0
            },
            "embedding": [0.4, 0.5, 0.6]
        }
    ]

def test_write_and_count(test_chunks):
    handler = ChromaDBHandler(collection_name="test_" + uuid.uuid4().hex)
    handler.write(test_chunks)
    assert handler.collection.count() == len(test_chunks)

def test_duplicate_ids_raise(test_chunks):
    handler = ChromaDBHandler(collection_name="test_" + uuid.uuid4().hex)
    handler.write(test_chunks)
    handler.write(test_chunks)
    assert handler.collection.count() == len(test_chunks)

@pytest.fixture
def mock_chroma_and_model():
    mock_client = MagicMock()
    mock_collection = MagicMock()
    mock_client.get_or_create_collection.return_value = mock_collection
    mock_model = MagicMock()
    mock_model.encode.return_value = [[0.1, 0.2, 0.3]]
    return mock_client, mock_collection, mock_model


def test_query_returns_formatted_results(mock_chroma_and_model):
    mock_client, mock_collection, mock_model = mock_chroma_and_model

    mock_collection.query.return_value = {
        "ids": [["doc1-0"]],
        "documents": [["text1"]],
        "metadatas": [[{"filename": "doc1", "chunk_index": 0}]],
        "distances": [[0.123]]
    }

    with patch("chromdb_handler.chromadb.Client", return_value=mock_client), \
         patch("chromdb_handler.SentenceTransformer", return_value=mock_model):

        handler = ChromaDBHandler(collection_name="test_coll")
        results = handler.query("searched_text", n_results=1)

    assert len(results) == 1
    assert results[0]["id"] == "doc1-0"
    assert results[0]["document"] == "text1"
    assert results[0]["metadata"] == {"filename": "doc1", "chunk_index": 0}
    assert results[0]["distance"] == 0.123

    mock_model.encode.assert_called_once_with(
        ["searched_text"], show_progress_bar=False, normalize_embeddings=True
    )

    args, kwargs = mock_collection.query.call_args
    assert kwargs["query_embeddings"] == [[0.1, 0.2, 0.3]]
    assert kwargs["n_results"] == 1

@pytest.fixture
def mock_pipeline():
    with patch("chromdb_handler.Chunkifier") as MockChunkifier, \
         patch("chromdb_handler.ChromaDBHandler") as MockDB:
        mock_chunkifier = MagicMock()
        mock_chunkifier.chunkify.return_value = [
            {
                "text": "abc",
                "metadata": {
                    "filename": "doc1",
                    "chunk_index": 0
                }
            }
        ]
        mock_chunkifier.embed.return_value = [
            {
                "embedding": [0.1, 0.2, 0.3],
                "metadata": {
                    "filename": "doc1",
                    "chunk_index": 0
                },
                "text": "abc"
            }
        ]
        mock_db = MagicMock()
        mock_db.query.return_value = [
            {
                "id": "doc1-0",
                "document": "abc",
                "metadata": {
                    "filename": "doc1"
                },
                "distance": 0.12
            }
        ]
        MockChunkifier.return_value = mock_chunkifier
        MockDB.return_value = mock_db

        yield PDFSearchClient(), mock_chunkifier, mock_db


def test_ingest_pdfs(mock_pipeline):
    client, mock_chunkifier, mock_db = mock_pipeline
    client.ingest_pdfs(["f1.pdf", "f2.pdf"])

    mock_chunkifier.load_from_pdfs.assert_called_once_with(["f1.pdf", "f2.pdf"])
    mock_chunkifier.chunkify.assert_called_once()
    mock_chunkifier.embed.assert_called_once()
    mock_db.write.assert_called_once()


def test_ingest_jsonl(mock_pipeline):
    client, mock_chunkifier, mock_db = mock_pipeline
    client.ingest_jsonl("docs.jsonl")

    mock_chunkifier.load_from_jsonl.assert_called_once_with("docs.jsonl")
    mock_chunkifier.chunkify.assert_called_once()
    mock_chunkifier.embed.assert_called_once()
    mock_db.write.assert_called_once()


def test_search(mock_pipeline):
    client, _, mock_db = mock_pipeline
    results = client.search("test", n_results=3)

    mock_db.query.assert_called_once_with("test", n_results=3)
    assert results[0]["id"] == "doc1-0"
    assert results[0]["document"] == "abc"

def test_rag_builds_prompt_and_returns_answer(monkeypatch):
    fake_results = {
        "documents": [["This is chunk A", "This is chunk B"]],
        "metadatas": [[
            {"filename": "file1.pdf", "chunk_index": 0},
            {"filename": "file2.pdf", "chunk_index": 1},
        ]]
    }

    client = PDFSearchClient()
    client.search = MagicMock(return_value=fake_results)

    fake_response = {"message": {"content": "Mocked answer"}}
    client.ollama.chat = MagicMock(return_value=fake_response)

    answer = client.rag("What is inside?", n_results=2)

    assert "Mocked answer" == answer
    client.search.assert_called_once_with("What is inside?", n_results=2)
    client.ollama.chat.assert_called_once()

    sent_prompt = client.ollama.chat.call_args[1]["messages"][0]["content"]
    assert "file1.pdf" in sent_prompt
    assert "This is chunk A" in sent_prompt
    assert "file2.pdf" in sent_prompt
    assert "This is chunk B" in sent_prompt
