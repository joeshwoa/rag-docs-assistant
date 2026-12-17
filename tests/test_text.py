from app.controllers.data import safe_filename
from app.core.idempotency import args_hash
from app.core.text import chunk_text, detect_language, normalize_arabic


def test_normalize_arabic_unifies_variants():
    assert normalize_arabic("أَحْمَد إلى مدرسة") == "احمد الي مدرسه"
    assert normalize_arabic("مـــرحبا") == "مرحبا"


def test_detect_language():
    assert detect_language("ما هي مدة الاسترجاع؟") == "ar"
    assert detect_language("How many leave days?") == "en"


def test_chunking_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(200))
    chunks = chunk_text(text, chunk_size=300, overlap=60)
    assert len(chunks) > 5 and all(len(c) <= 300 for c in chunks)
    assert set(chunks[0].split()[-5:]) & set(chunks[1].split()[:15])


def test_chunking_hard_splits_and_empty():
    assert all(len(c) <= 500 for c in chunk_text("x" * 2000, chunk_size=500, overlap=50))
    assert chunk_text("  \n\n ") == []


def test_safe_filename_strips_paths_and_keeps_arabic():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("سياسة الإرجاع (2025).PDF") == "سياسة_الإرجاع_2025.pdf"


def test_args_hash_is_order_independent():
    assert args_hash("t", {"a": 1, "b": 2}) == args_hash("t", {"b": 2, "a": 1})
    assert args_hash("t", {"a": 1}) != args_hash("other", {"a": 1})
