import pytest
import uuid
from unittest.mock import MagicMock, patch
from chromdb_handler import ChromaDBHandler

@pytest.fixture
def test_chunks():
    return [
        {"text": "Hello world", "metadata": {"filename": "doc1", "chunk_index": 0}, "embedding": [0.1, 0.2, 0.3]},
        {"text": "Foo bar", "metadata": {"filename": "doc2", "chunk_index": 0}, "embedding": [0.4, 0.5, 0.6]}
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
