import chromadb
from typing import List
from sentence_transformers import SentenceTransformer

from chunkifier import Chunkifier

class ChromaDBHandler:
    def __init__(
            self,
            model: str="all-MiniLM-L6-v2",
            collection_name: str="my_collection"
        ):
        self.chroma_client = chromadb.Client()
        self.collection = self.chroma_client.get_or_create_collection(
            name=collection_name
        )
        self.model = SentenceTransformer(model)

    def write(self, chunks: List[dict]):
        self.collection.add(
            ids=[
                f"{c['metadata']['filename']}-{c['metadata']['chunk_index']}"
                for c in chunks
            ],
            embeddings=[c["embedding"] for c in chunks],
            documents=[c["text"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks]
        )

    def query(self, request: str, n_results: int=5) -> List[dict]:
        results = self.collection.query(
            query_embeddings=self.model.encode(
                [request],
                show_progress_bar=False,
                normalize_embeddings=True,
            ),
            n_results=n_results
        )
        output = []
        for idx in range(len(results["ids"][0])):
            output.append({
                "id": results["ids"][0][idx],
                "document": results["documents"][0][idx],
                "metadata": results["metadatas"][0][idx],
                "distance": results["distances"][0][idx],
            })
        return output


class PDFSearchClient:
    def __init__(
            self,
            model_name: str="all-MiniLM-L6-v2",
            collection: str="pdf_collection"
        ):
        self.chunkifier = Chunkifier()
        self.db = ChromaDBHandler(
            collection_name=collection,
            model_name=model_name
        )

    def ingest_pdfs(self, pdf_files: List[str]):
        self.chunkifier.load_from_pdfs(pdf_files)
        chunks = self.chunkifier.chunkify()
        embedded = self.chunkifier.embed(chunks)
        self.db.write(embedded)

    def ingest_jsonl(self, jsonl_file: str):
        self.chunkifier.load_from_jsonl(jsonl_file)
        chunks = self.chunkifier.chunkify()
        embedded = self.chunkifier.embed(chunks)
        self.db.write(embedded)

    def search(self, query: str, n_results: int=5) -> List[dict]:
        return self.db.query(query, n_results=n_results)
