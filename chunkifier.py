from typing import List
import json
from itertools import chain
from concurrent.futures import ProcessPoolExecutor
from sentence_transformers import SentenceTransformer

from pdf_reader import BatchReader
from chromdb_handler import ChromaDBHandler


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
