from __future__ import annotations

from typing import Any

from similarity.cosine_similarity import CosineSimilarityService


class RankingEngine:
    def __init__(self, similarity_service: CosineSimilarityService) -> None:
        self._similarity_service = similarity_service

    def rank(
        self,
        job_embedding: list[float],
        resumes: list[dict[str, Any]],
        top_k: int,
    ) -> list[dict[str, Any]]:
        scored: list[dict[str, Any]] = []

        for resume in resumes:
            embedding = resume.get('embedding')
            if not embedding:
                continue

            score = self._similarity_service.compute(job_embedding, embedding)
            scored.append(
                {
                    'resume_id': resume['resume_id'],
                    'candidate_name': resume.get('candidate_name'),
                    'candidate_email': resume.get('candidate_email'),
                    'skills': resume.get('skills', []),
                    # Cosine similarity in [-1, 1]; typical semantic matches are often modest (e.g. 0.2–0.6).
                    'score': round(score, 6),
                    'score_percent': round(score * 100, 2),
                }
            )

        scored.sort(key=lambda item: item['score'], reverse=True)
        return scored[:top_k]
