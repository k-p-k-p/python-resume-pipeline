from __future__ import annotations

from io import BytesIO

from docx import Document
from pypdf import PdfReader


class ResumeParser:
    SUPPORTED_EXTENSIONS = ('.pdf', '.docx')

    def parse(self, filename: str, file_bytes: bytes) -> str:
        extension = self._get_extension(filename)

        if extension == '.pdf':
            return self._extract_text_from_pdf(file_bytes)
        if extension == '.docx':
            return self._extract_text_from_docx(file_bytes)

        raise ValueError('Unsupported file format. Only PDF and DOCX are allowed.')

    def _extract_text_from_pdf(self, file_bytes: bytes) -> str:
        reader = PdfReader(BytesIO(file_bytes))
        text_parts = [page.extract_text() or '' for page in reader.pages]
        text = '\n'.join(text_parts).strip()
        if not text:
            raise ValueError('Could not extract text from PDF resume.')
        return text

    def _extract_text_from_docx(self, file_bytes: bytes) -> str:
        document = Document(BytesIO(file_bytes))
        text_parts = [para.text for para in document.paragraphs if para.text]
        text = '\n'.join(text_parts).strip()
        if not text:
            raise ValueError('Could not extract text from DOCX resume.')
        return text

    def _get_extension(self, filename: str) -> str:
        lowered = filename.lower().strip()
        for ext in self.SUPPORTED_EXTENSIONS:
            if lowered.endswith(ext):
                return ext
        return ''
