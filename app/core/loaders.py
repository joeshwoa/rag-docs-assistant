"""Turn stored files into (page_number, text) units."""

from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader


@dataclass
class Page:
    number: int | None  # 1-based for PDFs, None for plain text
    text: str


def load_file(path: Path) -> list[Page]:
    ext = path.suffix.lower()
    if ext == ".pdf":
        reader = PdfReader(str(path))
        return [Page(number=i + 1, text=p.extract_text() or "") for i, p in enumerate(reader.pages)]
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1256", errors="replace")  # common legacy Arabic encoding
    return [Page(number=None, text=text)]
