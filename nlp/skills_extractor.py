from __future__ import annotations

import json
import os
from typing import Iterable

import spacy
from spacy.matcher import PhraseMatcher


class SkillsExtractor:
    def __init__(self, skills_file_path: str) -> None:
        self._skills_file_path = self._resolve_path(skills_file_path)
        self._skills = self._load_skills(self._skills_file_path)

        self._nlp = spacy.blank('en')
        self._matcher = PhraseMatcher(self._nlp.vocab, attr='LOWER')
        patterns = [self._nlp.make_doc(skill) for skill in self._skills]
        self._matcher.add('SKILLS', patterns)

    def extract(self, text: str) -> list[str]:
        doc = self._nlp(text)
        matches = self._matcher(doc)
        found = {doc[start:end].text.lower() for _, start, end in matches}
        return sorted(found)

    def _load_skills(self, skills_file_path: str) -> list[str]:
        with open(skills_file_path, 'r', encoding='utf-8') as skills_file:
            data = json.load(skills_file)

        if not isinstance(data, Iterable):
            raise ValueError('Skills data must be a JSON array.')

        cleaned = [str(skill).strip().lower() for skill in data if str(skill).strip()]
        if not cleaned:
            raise ValueError('Skills list is empty.')
        return cleaned

    def _resolve_path(self, relative_path: str) -> str:
        service_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return os.path.join(service_root, relative_path)
