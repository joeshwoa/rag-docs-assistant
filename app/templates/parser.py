"""Locale-aware prompt templates (Arabic / English)."""

import importlib
from string import Template

SUPPORTED = ("en", "ar")


class TemplateParser:
    def __init__(self, language: str = "en", default_language: str = "en"):
        self.default_language = default_language if default_language in SUPPORTED else "en"
        self.language = language if language in SUPPORTED else self.default_language
        self._cache: dict[str, dict] = {}

    def _templates(self, lang: str) -> dict:
        if lang not in self._cache:
            self._cache[lang] = importlib.import_module(f"app.templates.locales.{lang}").TEMPLATES
        return self._cache[lang]

    def for_language(self, lang: str) -> "TemplateParser":
        return TemplateParser(lang, self.default_language)

    def get(self, key: str, **variables) -> str:
        """Template in the current language, falling back to the default language."""
        tpl = self._templates(self.language).get(key) or self._templates(self.default_language).get(key)
        if tpl is None:
            raise KeyError(f"no template named {key!r}")
        return Template(tpl).safe_substitute({k: "" if v is None else v for k, v in variables.items()})
