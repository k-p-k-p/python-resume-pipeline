from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId

from database.mongo_client import MongoDBClient


class JobRepository:
    def __init__(self, db_client: MongoDBClient) -> None:
        self._collection = db_client.collection('jobs')

    def create_job(
        self,
        job_title: str,
        job_description: str,
        embedding: list[float],
        *,
        job_category: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        document: dict[str, Any] = {
            'job_title': job_title,
            'job_description': job_description,
            'embedding': embedding,
            'created_at': now,
            'updated_at': now,
        }
        if job_category is not None:
            document['job_category'] = job_category

        inserted_id = self._collection.insert_one(document).inserted_id
        out: dict[str, Any] = {
            'job_id': str(inserted_id),
            'job_title': job_title,
            'message': 'Job created successfully',
        }
        if job_category is not None:
            out['job_category'] = job_category
        return out

    def get_job_by_id(self, job_id: str) -> dict[str, Any] | None:
        if not ObjectId.is_valid(job_id):
            return None

        item = self._collection.find_one({'_id': ObjectId(job_id)})
        if not item:
            return None

        return {
            'job_id': str(item['_id']),
            'job_title': item.get('job_title'),
            'job_description': item.get('job_description', ''),
            'embedding': item.get('embedding'),
            'job_category': item.get('job_category'),
        }

    def update_job_embedding(self, job_id: str, embedding: list[float]) -> bool:
        if not ObjectId.is_valid(job_id):
            return False

        result = self._collection.update_one(
            {'_id': ObjectId(job_id)},
            {
                '$set': {
                    'embedding': embedding,
                    'updated_at': datetime.now(timezone.utc),
                }
            },
        )
        return result.modified_count > 0
