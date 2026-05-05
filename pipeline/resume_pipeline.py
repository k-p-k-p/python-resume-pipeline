from __future__ import annotations

from typing import Any

from ai.embedding_model import EmbeddingModel
from database.resume_repository import ResumeRepository
from nlp.skills_extractor import SkillsExtractor
from parsers.resume_parser import ResumeParser
from preprocessing.text_cleaner import TextCleaner


class ResumePipeline:
    def __init__(
        self,
        parser: ResumeParser,
        cleaner: TextCleaner,
        skills_extractor: SkillsExtractor,
        embedding_model: EmbeddingModel,
        resume_repository: ResumeRepository,
    ) -> None:
        self._parser = parser
        self._cleaner = cleaner
        self._skills_extractor = skills_extractor
        self._embedding_model = embedding_model
        self._resume_repository = resume_repository

    def process_upload(
        self,
        filename: str,
        file_bytes: bytes,
        candidate_name: str | None,
        candidate_email: str | None,
    ) -> dict[str, Any]:
        parsed_text = self._parser.parse(filename=filename, file_bytes=file_bytes)
        cleaned_text = self._cleaner.clean(parsed_text)
        skills = self._skills_extractor.extract(cleaned_text)
        embedding_chunks: list[str] = []
        if skills:
            embedding_chunks.append(
                'Technical skills and role-relevant keywords: ' + ', '.join(skills) + '.'
            )
        embedding_chunks.append(cleaned_text.strip())
        embedding_source = '\n\n'.join(embedding_chunks)
        embedding = self._embedding_model.encode(embedding_source)

        return self._resume_repository.create_resume(
            filename=filename,
            raw_text=parsed_text,
            cleaned_text=cleaned_text,
            skills=skills,
            embedding=embedding,
            candidate_name=candidate_name,
            candidate_email=candidate_email,
        )
