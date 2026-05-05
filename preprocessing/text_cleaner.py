import re


class TextCleaner:
    _whitespace_regex = re.compile(r"\s+")
    _non_text_regex = re.compile(r"[^a-zA-Z0-9\n\+\#\.\-\_\s]")

    def clean(self, text: str) -> str:
        text = text.replace("\\x00", " ")
        text = self._non_text_regex.sub(" ", text)
        text = self._whitespace_regex.sub(" ", text)
        return text.strip().lower()
