from __future__ import annotations

from threading import Lock

import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    _instance: SentenceTransformer | None = None
    _instance_lock = Lock()

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2') -> None:
        self._model_name = model_name
        self._model = self._get_or_create_model(model_name)

    @classmethod
    def _get_or_create_model(cls, model_name: str) -> SentenceTransformer:
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = SentenceTransformer(model_name)
        return cls._instance

    @staticmethod
    def compose_job_text(job_title: str, job_description: str) -> str:
        title = (job_title or '').strip()
        body = (job_description or '').strip()
        if not body:
            raise ValueError('Job description cannot be empty.')
        if title:
            return f'{title}\n\n{body}'
        return body

    def encode(self, text: str) -> list[float]:
        if not text.strip():
            raise ValueError('Text for embedding cannot be empty.')

        vector = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(vector, dtype=float).tolist()

    def encode_job(self, job_title: str, job_description: str) -> list[float]:
        return self.encode(self.compose_job_text(job_title, job_description))
