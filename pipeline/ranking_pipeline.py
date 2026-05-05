from __future__ import annotations

from typing import Any

from ai.embedding_model import EmbeddingModel
from database.job_repository import JobRepository
from database.resume_repository import ResumeRepository
from ranking.ranking_engine import RankingEngine


class RankingPipeline:
    def __init__(
        self,
        job_repository: JobRepository,
        resume_repository: ResumeRepository,
        embedding_model: EmbeddingModel,
        ranking_engine: RankingEngine,
    ) -> None:
        self._job_repository = job_repository
        self._resume_repository = resume_repository
        self._embedding_model = embedding_model
        self._ranking_engine = ranking_engine

    def rank_candidates(self, job_id: str, top_k: int) -> dict[str, Any]:
        job = self._job_repository.get_job_by_id(job_id)
        if not job:
            raise LookupError('Job not found')

        job_embedding = job.get('embedding')
        if not job_embedding:
            job_embedding = self._embedding_model.encode_job(
                job_title=job['job_title'] or '',
                job_description=job['job_description'],
            )
            self._job_repository.update_job_embedding(job_id=job_id, embedding=job_embedding)

        resumes = self._resume_repository.list_resumes()
        ranked_candidates = self._ranking_engine.rank(
            job_embedding=job_embedding,
            resumes=resumes,
            top_k=top_k,
        )

        return {
            'job_id': job['job_id'],
            'job_title': job['job_title'],
            'job_category': job.get('job_category'),
            'total_resumes_considered': len(resumes),
            'ranked_candidates': ranked_candidates,
        }
