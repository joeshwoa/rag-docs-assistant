"""Text utilities: Arabic normalization, language detection and chunking."""

import re

_TASHKEEL = re.compile(r"[\u0610-\u061A\u064B-\u065F\u0670\u06D6-\u06ED]")
_TATWEEL = "\u0640"
_ARABIC_CHARS = re.compile(r"[\u0600-\u06FF]")
_LATIN_CHARS = re.compile(r"[A-Za-z]")


def normalize_arabic(text: str) -> str:
    """Light normalization so that spelling variants match in keyword search.

    Removes diacritics and tatweel, unifies alef/yaa/taa-marbuta forms. Used for the
    full-text index and for queries; the original text is kept for display.
    """
    text = _TASHKEEL.sub("", text).replace(_TATWEEL, "")
    text = re.sub("[إأآٱ]", "ا", text)
    text = text.replace("ى", "ي").replace("ة", "ه").replace("ؤ", "و").replace("ئ", "ي")
    return text


def detect_language(text: str) -> str:
    """Return 'ar' if the text is mostly Arabic script, else 'en'."""
    ar = len(_ARABIC_CHARS.findall(text))
    lat = len(_LATIN_CHARS.findall(text))
    return "ar" if ar > lat else "en"


def clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


_SENTENCE_END = re.compile(r"(?<=[.!?؟。])\s+|\n+")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Split text into overlapping chunks of roughly `chunk_size` characters.

    Paragraph and sentence boundaries are preferred; a single very long sentence is
    hard-split. Overlap carries the tail of the previous chunk into the next one so an
    answer that spans a boundary is still retrievable.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    text = clean_text(text)
    if not text:
        return []

    pieces: list[str] = []
    for part in _SENTENCE_END.split(text):
        part = part.strip()
        if not part:
            continue
        while len(part) > chunk_size:
            pieces.append(part[:chunk_size])
            part = part[chunk_size - overlap :]
        pieces.append(part)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip() if current else piece
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        # start the tail at a word boundary
        if " " in tail:
            tail = tail[tail.index(" ") + 1 :]
        current = f"{tail} {piece}".strip()
        if len(current) > chunk_size:
            current = piece
    if current:
        chunks.append(current)
    return chunks
