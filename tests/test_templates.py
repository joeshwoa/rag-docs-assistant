from app.templates.parser import TemplateParser


def test_language_selection_and_substitution():
    ar = TemplateParser("ar")
    assert "أجب" in ar.get("agent_system", project="HR")
    assert "HR" in ar.get("agent_system", project="HR")
    en = ar.for_language("en")
    assert en.get("footer", question="Why?").startswith("Using only the passages above")


def test_unknown_language_falls_back_to_default():
    assert TemplateParser("fr", "en").language == "en"


def test_document_template_with_page():
    t = TemplateParser("en")
    out = t.get("document", label="S1", filename="a.pdf", text="hello", page=t.get("page", page=2))
    assert out == "## Passage [S1] (file: a.pdf, page 2)\nhello"
