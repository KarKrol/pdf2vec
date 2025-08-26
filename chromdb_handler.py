import chromadb
from typing import List
import json
from itertools import chain
from ollama import Client

from concurrent.futures import ProcessPoolExecutor
from sentence_transformers import SentenceTransformer

from pdf_reader import BatchReader

class Chunkifier:
    def __init__(self, chunk_size: int=500, max_workers: int=4):
        self.data = []
        self.chunk_size = chunk_size
        self.max_workers = max_workers

    def load_from_pdfs(self, pdf_list: List[str]):
        batch_reader = BatchReader(pdf_list)
        self.data = batch_reader.to_dict()

    def load_from_jsonl(self, jsonl_file: str):
        with open(jsonl_file, "r") as jl:
            for line in jl:
                self.data.append(json.loads(line))

    def _chunkify(self, pdf_data: dict) -> List[dict]:
        words = pdf_data["text"].split()
        chunks = []
        for chunk_index, chunk_location in enumerate(
            range(0, len(words), self.chunk_size)
        ):
            chunks.append(
                {
                    "text": " ".join(
                        words[
                            chunk_location : chunk_location + self.chunk_size
                        ]
                    ),
                    "metadata": {
                        "filename": pdf_data["filename"],
                        "chunk_index": chunk_index
                    }
                }
            )
        return chunks

    def chunkify(self) -> List[dict]:
        with ProcessPoolExecutor(max_workers=self.max_workers) as executor:
            chunks = executor.map(self._chunkify, self.data)
        return list(chain(*chunks))

    def embed(self, model: str="all-MiniLM-L6-v2") -> List[dict]:
        model = SentenceTransformer(model)
        chunks = self.chunkify()
        embedings = model.encode(
            [chunk["text"] for chunk in chunks],
            show_progress_bar=True,
            normalize_embeddings=True,
        )
        output = []
        for chunk, embeding in zip(chunks, embedings):
            output.append(
                {
                    "metadata": chunk["metadata"],
                    "embeding": embeding,
                    "text": chunk["text"]
                }
            )
        return output

    def write_to_db(self, db_name: str="my_collection"):
        handler = ChromaDBHandler(collection_name=db_name)
        handler.write(self.embed())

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
            collection: str="pdf_collection",
            hostname: str="http://localhost:11434"
        ):
        self.chunkifier = Chunkifier()
        self.db = ChromaDBHandler(
            collection_name=collection,
            model=model_name
        )
        self.ollama = Client(host=hostname)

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
    
    def rag(self, query: str, n_results: int=5) -> str:
        results = self.search(query, n_results=n_results)
        docs = results["documents"][0]
        metas = results["metadatas"][0]
        context_parts = []
        for doc, meta in zip(docs, metas):
            filename = meta.get("filename", "unknown")
            chunk_id = meta.get("chunk_index", "?")
            context_parts.append(f"[From {filename}, chunk {chunk_id}]\n{doc}")
        context = "\n\n".join(context_parts)
        prompt = (
            "Answer the question using only the context below. "
            "Always mention the source file in your answer.\n\n"
            f"Context:\n{context}\n\n"
            f"Question: {query}\n\n"
            "Answer:"
        )
        return self.ollama.chat(messages=[
            {
                "role": "user",
                "content": prompt
            }
        ])["message"]["content"]