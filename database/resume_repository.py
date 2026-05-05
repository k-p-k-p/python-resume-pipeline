from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from bson import ObjectId

from database.mongo_client import MongoDBClient


class ResumeRepository:
    def __init__(self, db_client: MongoDBClient) -> None:
        self._collection = db_client.collection('resumes')
        self._collection.create_index('candidate_email')

    def create_resume(
        self,
        filename: str,
        raw_text: str,
        cleaned_text: str,
        skills: list[str],
        embedding: list[float],
        candidate_name: str | None,
        candidate_email: str | None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc)
        document = {
            'filename': filename,
            'candidate_name': candidate_name,
            'candidate_email': candidate_email,
            'raw_text': raw_text,
            'cleaned_text': cleaned_text,
            'skills': skills,
            'embedding': embedding,
            'created_at': now,
            'updated_at': now,
        }

        inserted_id = self._collection.insert_one(document).inserted_id
        return {
            'resume_id': str(inserted_id),
            'filename': filename,
            'candidate_name': candidate_name,
            'candidate_email': candidate_email,
            'skills': skills,
            'message': 'Resume processed and stored successfully',
        }

    def list_resumes(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        for item in self._collection.find({}, {'embedding': 1, 'skills': 1, 'candidate_name': 1, 'candidate_email': 1}):
            records.append(
                {
                    'resume_id': str(item['_id']),
                    'embedding': item.get('embedding', []),
                    'skills': item.get('skills', []),
                    'candidate_name': item.get('candidate_name'),
                    'candidate_email': item.get('candidate_email'),
                }
            )
        return records

    def get_resume_by_id(self, resume_id: str) -> dict[str, Any] | None:
        if not ObjectId.is_valid(resume_id):
            return None

        item = self._collection.find_one({'_id': ObjectId(resume_id)})
        if not item:
            return None

        item['resume_id'] = str(item.pop('_id'))
        return item
