from __future__ import annotations

from typing import Sequence

from sklearn.metrics.pairwise import cosine_similarity


class CosineSimilarityService:
    def compute(self, vector_a: Sequence[float], vector_b: Sequence[float]) -> float:
        similarity = cosine_similarity([vector_a], [vector_b])[0][0]
        return float(similarity)
